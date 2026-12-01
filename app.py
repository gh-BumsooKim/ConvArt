"""ConvArt - Gradio interface.

Runs unchanged locally and on Hugging Face Spaces::

    python app.py                      # http://127.0.0.1:7860

On a ZeroGPU Space the backbone is loaded on CPU at start-up and moved onto
the GPU inside the request handler, which is what ZeroGPU requires.

Environment:
    CONVART_CKPT            local checkpoint path
    CONVART_WEIGHTS_REPO    Hugging Face model repo to pull the checkpoint from
    HF_TOKEN                only needed for a private or gated weight repo
    CONVART_MAX_CANDIDATES  upper bound on the candidate slider (8 on ZeroGPU, else 24)
    CONVART_GPU_DURATION    ZeroGPU budget per request, seconds (default 180)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import traceback

# Gradio's start-up self-check talks to 127.0.0.1; keep it off any local proxy.
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

ON_SPACES = bool(os.environ.get("SPACE_ID"))
ON_ZEROGPU = os.environ.get("SPACES_ZERO_GPU") in ("true", "1")

if ON_ZEROGPU:
    # `spaces` hooks CUDA initialisation and refuses to load once CUDA is up,
    # so it has to come before torch and anything that imports torch.
    import spaces

from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from convart.conditioning import uniform_weights
from convart.config import load_config
from convart.imageio import to_numpy
from convart.pipeline import ConvArtPipeline, resolve_seed

# A ZeroGPU call is time-boxed and each candidate costs a full DDIM sweep, so
# default to the smallest useful sweep there and let $CONVART_MAX_CANDIDATES raise it.
MAX_CANDIDATES = int(os.environ.get("CONVART_MAX_CANDIDATES", 8 if ON_ZEROGPU else 24))
# ZeroGPU bills 1.5x what you ask for, and a free account is capped at 120s per
# call, so 80 is the ceiling there. A PRO account can go far higher: raise
# $CONVART_GPU_DURATION to match whatever a real run on your slice costs.
GPU_DURATION = int(os.environ.get("CONVART_GPU_DURATION", 80))
# Rendering one weight with an adapter that already exists is seconds of work.
PREVIEW_DURATION = int(os.environ.get("CONVART_PREVIEW_DURATION", 30))
ADAPTER_DIR = Path(tempfile.gettempdir()) / "convart-adapters"
EXAMPLES_DIR = Path(__file__).resolve().parent / "assets" / "examples"

CONFIG = load_config()
_PIPELINE: ConvArtPipeline | None = None


def gpu_task(fn=None, *, duration=None):
    """No-op locally; a ZeroGPU allocation request on a ZeroGPU Space.

    ZeroGPU reserves 1.5x the requested duration and a free account is capped
    at 120s, so each entry point asks only for what it needs.
    """
    if fn is None:
        return lambda inner: gpu_task(inner, duration=duration)
    if not ON_ZEROGPU:
        return fn
    return spaces.GPU(duration=duration or GPU_DURATION)(fn)


def adapter_key(image1, image2) -> str:
    """Identify the pair an adapter belongs to.

    Keyed on the images alone: the adapter is fitted to the pair, and the seed
    only draws the sampling noise, so changing the seed must not throw away a
    minute of tuning.
    """
    digest = hashlib.sha1()
    for image in (image1, image2):
        digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()[:16]


def ready_pipeline():
    """The pipeline, on the GPU this request was given."""
    pipeline = get_pipeline()
    if torch.cuda.is_available() and pipeline.backbone.device.type != "cuda":
        pipeline.backbone.to("cuda")
    # ZeroGPU may have moved the weights without going through our `to`, which
    # leaves the inner LightningModule's cached device stale.
    pipeline.backbone.sync_device()
    return pipeline


def get_pipeline() -> ConvArtPipeline:
    """Load the backbone once.  On ZeroGPU it starts on CPU and is moved later."""
    global _PIPELINE
    if _PIPELINE is None:
        print("[ConvArt] loading backbone ...", flush=True)
        # ZeroGPU attaches a GPU only inside a request handler, so load on CPU
        # and let `synthesize` move the weights across.
        _PIPELINE = ConvArtPipeline.from_config(CONFIG, device="cpu" if ON_ZEROGPU else None)
        print("[ConvArt] backbone ready on %s" % _PIPELINE.backbone.device, flush=True)
    return _PIPELINE


if ON_SPACES:
    # On a Space, pay the checkpoint load at start-up rather than making the first
    # visitor wait for it. On ZeroGPU this also has to happen outside the GPU
    # handler: the model loads on CPU here and moves to the GPU per request.
    torch.set_grad_enabled(True)
    get_pipeline()


@gpu_task
def synthesize(image1, image2, seed, num_candidates, guidance_scale, retune,
               progress=gr.Progress()):
    if image1 is None or image2 is None:
        raise gr.Error("Please provide both input images.")

    pipeline = ready_pipeline()
    print("[ConvArt] running on %s" % pipeline.backbone.device, flush=True)

    stored = ADAPTER_DIR / (adapter_key(image1, image2) + ".pt")
    reuse = bool(not retune and stored.exists())

    num_candidates = int(num_candidates)
    weights = uniform_weights(num_candidates, float(CONFIG.sampling.v_min), float(CONFIG.sampling.v_max))
    seed = resolve_seed(int(seed))

    pipeline.config.sampling.guidance_scale = float(guidance_scale)

    # Tuning is most of the wait, so it owns most of the bar.
    def on_tune_step(step, total, loss):
        progress(0.05 + 0.60 * step / total, desc=f"Tuning on this pair — step {step}/{total}")

    def on_sample_batch(done, total):
        progress(0.65 + 0.35 * done / total, desc=f"Sampling candidates — {done}/{total}")

    try:
        progress(0.02, desc="Preparing inputs ...")
        inputs = pipeline.prepare_inputs(image1, image2)
        if reuse:
            progress(0.60, desc="Reusing the adapter already fitted to this pair")
            pipeline.load_adapter(stored)
            tune_seconds = 0.0
        else:
            tune_seconds = pipeline.tune(inputs, on_step=on_tune_step)
            pipeline.save_adapter(stored)
        sample_started = time.perf_counter()
        images = pipeline.sample(inputs, weights, on_batch=on_sample_batch)
        sample_seconds = time.perf_counter() - sample_started
    except Exception:
        pipeline.reset()
        raise gr.Error("Synthesis failed:\n" + traceback.format_exc(limit=3))
    else:
        pipeline.reset()

    gallery = [(to_numpy(image), f"v = {weight:.2f}") for weight, image in zip(weights, images)]
    # Closest sampled weight to the midpoint of the blend; the slider's values are
    # chosen so v = 0.5 is always among them.
    midpoint = min(range(len(weights)), key=lambda i: abs(weights[i] - 0.5))

    fitting = "reused the adapter" if reuse else f"tuning {tune_seconds:.1f}s"
    log = (
        f"seed {seed}  ·  {fitting}, sampling {sample_seconds:.1f}s  ·  "
        f"delta {CONFIG.conditioning.delta_deg:.0f}°  ·  "
        f"LoRA rank {CONFIG.tuning.lora_rank}, {CONFIG.tuning.steps} steps  ·  "
        f"CFG {guidance_scale}, DDIM {CONFIG.sampling.ddim_steps}"
    )
    return gallery, to_numpy(images[midpoint]), log


@gpu_task(duration=PREVIEW_DURATION)
def render_weight(image1, image2, v, seed, guidance_scale, progress=gr.Progress()):
    """Render a single condition weight with the adapter already fitted.

    This is the exploration the method is for: the adapter belongs to the pair,
    not to any one weight, so moving along the blend manifold costs one DDIM
    sweep instead of another round of tuning.
    """
    if image1 is None or image2 is None:
        raise gr.Error("Please provide both input images.")
    stored = ADAPTER_DIR / (adapter_key(image1, image2) + ".pt")
    if not stored.exists():
        raise gr.Error("No adapter for this pair yet — press Synthesize once first.")

    pipeline = ready_pipeline()
    pipeline.config.sampling.guidance_scale = float(guidance_scale)
    resolve_seed(int(seed))
    try:
        progress(0.1, desc="Loading this pair's adapter ...")
        inputs = pipeline.prepare_inputs(image1, image2)
        pipeline.load_adapter(stored)
        progress(0.4, desc="Rendering v = %.2f ..." % float(v))
        started = time.perf_counter()
        images = pipeline.sample(inputs, [float(v)])
        seconds = time.perf_counter() - started
    except Exception:
        pipeline.reset()
        raise gr.Error("Rendering failed:\n" + traceback.format_exc(limit=3))
    else:
        pipeline.reset()

    return (to_numpy(images[0]),
            f"v = {float(v):.2f}  ·  {seconds:.1f}s  ·  no tuning, adapter reused")


def _as_gradio_array(path):
    """Load an image the way the Image component will, so keys agree."""
    return np.array(Image.open(path).convert("RGB"))


def index_precomputed():
    """Map each example pair to the sweep stored beside it.

    Keyed the same way adapters are, so a click can find its stored result
    without the pair's name having to survive a round trip through the UI.
    """
    index = {}
    if not EXAMPLES_DIR.exists():
        return index
    for directory in sorted(p for p in EXAMPLES_DIR.iterdir() if p.is_dir()):
        meta = directory / "precomputed" / "meta.json"
        first, second = directory / "01.png", directory / "02.png"
        if meta.exists() and first.exists() and second.exists():
            key = adapter_key(_as_gradio_array(first), _as_gradio_array(second))
            index[key] = directory / "precomputed"
    return index


def show_precomputed(image1, image2):
    """Serve an example's stored sweep - instant, and no GPU time spent.

    The free ZeroGPU allowance is a few minutes a day shared by everyone who
    opens the Space, so clicking an example must not spend any of it.
    """
    if image1 is None or image2 is None:
        return [], None, ""
    stored = PRECOMPUTED.get(adapter_key(image1, image2))
    if stored is None:
        return [], None, "No stored sweep for this pair - press Synthesize."
    meta = json.loads((stored / "meta.json").read_text(encoding="utf-8"))
    gallery = [(str(stored / c["file"]), c["caption"]) for c in meta["candidates"]]
    middle = min(meta["candidates"],
                 key=lambda c: abs(float(c["caption"].split("=")[1]) - 0.5))
    log = (
        f"stored result  ·  seed {meta['seed']}  ·  "
        f"tuning {meta['tune_seconds']}s, sampling {meta['sample_seconds']}s on an RTX 3090  ·  "
        f"CFG {meta['guidance_scale']}  ·  press Synthesize to run it live"
    )
    return gallery, str(stored / middle["file"]), log


def discover_examples():
    if not EXAMPLES_DIR.exists():
        return []
    examples = []
    for directory in sorted(p for p in EXAMPLES_DIR.iterdir() if p.is_dir()):
        first = next((directory / f"01{s}" for s in (".png", ".jpg") if (directory / f"01{s}").exists()), None)
        second = next((directory / f"02{s}" for s in (".png", ".jpg") if (directory / f"02{s}").exists()), None)
        if first and second:
            examples.append([str(first), str(second)])
    return examples


PRECOMPUTED = index_precomputed()

DESCRIPTION = """
# ConvArt
### Convention-Aware Creative Synthesis via Diffusion for Design Domains
SIGGRAPH Asia 2026, Technical Communications &nbsp;·&nbsp;
[Project page](https://bumsookim00.com/ConvArt/) &nbsp;·&nbsp;
[Paper](https://doi.org/10.1145/3829339.3847844) &nbsp;·&nbsp;
[Code](https://github.com/gh-BumsooKim/ConvArt) &nbsp;·&nbsp;
[Weights](https://huggingface.co/BumsooKim00/ConvArt-weights)

Give it **two designs**. ConvArt fits a small adapter to that pair alone, placing the
two inputs on **orthogonal** axes of the conditioning space so neither overwrites the
other, then sweeps the **condition weight `v`** to produce a family of blended
candidates. `v = 0` and `v = 1` reproduce the inputs; everything between and beyond is a
design neither input had. Pick the one that matches your intent.
"""


def build_interface():
    with gr.Blocks(title="ConvArt", theme=gr.themes.Soft()) as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=4) as controls:
                with gr.Row():
                    image1 = gr.Image(label="Input x₁  (v = 0)", type="numpy", height=240)
                    image2 = gr.Image(label="Input x₂  (v = 1)", type="numpy", height=240)

                with gr.Row():
                    seed = gr.Number(label="Seed", value=-1, precision=0, info="-1 for random")
                    num_candidates = gr.Slider(
                        label="Candidates",
                        minimum=8,
                        maximum=max(8, MAX_CANDIDATES),
                        step=8,
                        value=8,
                        interactive=MAX_CANDIDATES > 8,
                        info=(
                            "weights evenly spaced over v ∈ [0, 4); 8 / 16 / 24 all hit v = 0.5"
                            if MAX_CANDIDATES > 8
                            else "fixed at 8 here: more would overrun the free ZeroGPU slice"
                        ),
                    )

                with gr.Accordion("Sampling", open=False):
                    guidance_scale = gr.Slider(
                        label="Guidance scale ω",
                        minimum=1.0,
                        maximum=7.5,
                        step=0.5,
                        value=float(CONFIG.sampling.guidance_scale),
                    )
                    gr.Markdown(
                        f"Fixed, as reported in the paper: offset **δ = {CONFIG.conditioning.delta_deg:.0f}°** "
                        f"(π/2), LoRA **rank {CONFIG.tuning.lora_rank}** for "
                        f"**{CONFIG.tuning.steps} steps**, DDIM **T = {CONFIG.sampling.ddim_steps}**, "
                        f"**η = {CONFIG.sampling.ddim_eta}**."
                    )

                retune = gr.Checkbox(
                    label="Fit a new adapter",
                    value=False,
                    info="off: reuse the adapter already fitted to this pair, and only sample",
                )
                run_button = gr.Button("Synthesize", variant="primary")

                with gr.Accordion("Explore one weight", open=False):
                    gr.Markdown(
                        "The adapter belongs to the **pair**, not to any one weight. Once a "
                        "pair has been synthesized, walking the blend manifold costs a single "
                        "DDIM sweep instead of another round of tuning."
                    )
                    v_weight = gr.Slider(
                        label="Condition weight v",
                        minimum=0.0,
                        maximum=4.0,
                        step=0.05,
                        value=0.5,
                        info="0 and 1 reproduce the inputs; beyond 1 keeps going around",
                    )
                    render_button = gr.Button("Render this v")

            with gr.Column(scale=5):
                gallery = gr.Gallery(
                    label="Candidates (sweep over v)",
                    columns=4,
                    height=460,
                    object_fit="contain",
                    show_label=True,
                )
                midpoint = gr.Image(label="Midpoint  (v = 0.5)", height=240)
                log = gr.Textbox(label="Run", lines=2, interactive=False)

            examples = discover_examples()
            if examples:
                # Rendered back into the left column, now that the components it
                # writes to exist.
                with controls:
                    gr.Examples(
                        examples=examples,
                        inputs=[image1, image2],
                        outputs=[gallery, midpoint, log],
                        fn=show_precomputed,
                        run_on_click=True,
                        cache_examples=False,
                        label="Example pairs — click for a stored result, no GPU time",
                    )

        gr.Markdown(
            "The first request for a pair tunes an adapter — about a minute on a consumer "
            "GPU — so queue times vary with load. Afterwards that pair is cheap: leave "
            "**Fit a new adapter** off and only the sampling runs."
        )

        run_button.click(
            synthesize,
            inputs=[image1, image2, seed, num_candidates, guidance_scale, retune],
            outputs=[gallery, midpoint, log],
        )
        render_button.click(
            render_weight,
            inputs=[image1, image2, v_weight, seed, guidance_scale],
            outputs=[midpoint, log],
        )
    return demo


if __name__ == "__main__":
    # A Space reaches the app through a proxy, so bind every interface there;
    # locally stay on the loopback address.
    build_interface().queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if ON_SPACES else "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
    )
