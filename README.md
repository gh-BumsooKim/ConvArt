<div align="center">

# ConvArt

### Convention-Aware Creative Synthesis via Diffusion for Design Domains

**SIGGRAPH Asia 2026, Technical Communications**

[Bumsoo Kim](https://bumsookim00.com/)<sup>1,2</sup> &nbsp;·&nbsp; [Sanghyun Seo](https://scholar.google.com/citations?user=k1SL428AAAAJ)<sup>1</sup>

<sup>1</sup>Chung-Ang University, South Korea &nbsp;&nbsp; <sup>2</sup>Smilegate AI

[**Project page**](https://bumsookim00.com/ConvArt/) &nbsp;·&nbsp;
[**Paper**](https://doi.org/10.1145/3829339.3847844) &nbsp;·&nbsp;
[**Video**](https://bumsookim00.com/ConvArt/#video)

![teaser](assets/docs/teaser.png)

<sub>Two inputs (left) and eight candidates swept over the condition weight `v`, produced by
`scripts/run_pair.py` with the defaults in this repository. Inputs from [OpenMoji](https://openmoji.org).</sub>

</div>

---

Give ConvArt **two designs**. It returns a family of new designs that blend both while
keeping the drawing conventions of each — rendering style, structure and palette.

Rather than enumerating what comes from where, ConvArt fits a small adapter to that one
pair, placing the two inputs on **orthogonal** axes of a spherical conditioning space so
neither heritage overwrites the other. Sweeping the **condition weight `v`** then
traverses the blend manifold: `v = 0` and `v = 1` reproduce the inputs, and everything
between and beyond is a design neither input had.

**One adapter per pair — 69 s and 15.3 GB of VRAM on a single RTX 3090.**

Measured at the defaults in `configs/convart.yaml` (256×256, 50 DDIM steps, CFG 3.0):

| | time | peak VRAM |
| --- | --- | --- |
| Load the checkpoint | 17–20 s | 4.8 GB, resident thereafter |
| **Tune the adapter**, 60 steps | **68.9 s** | **15.3 GB** (16.2 GB reserved) |
| Sample 1 candidate | 3.8 s | 5.2 GB |
| Sample 8 candidates | 11.6 s | 6.9 GB |
| Sample 24 candidates | 34.9 s | 6.9 GB |

Tuning is the whole cost; sampling from an adapter you already have is 1.45 s per
candidate. `tuning.batch_size` is the dial if the card is smaller — and it buys time
as well as memory, at some cost in how settled the loss is:

| `tuning.batch_size` | tune | peak VRAM | loss over the last 10 steps |
| --- | --- | --- | --- |
| 16 (default) | 68.9 s | 15.3 GB | 0.0132 |
| 8 | 36.8 s | 10.1 GB | 0.0182 |
| 4 | 22.1 s | 7.5 GB | 0.0199 |
| 2 | 17.0 s | 6.2 GB | 0.0239 |

The paper quotes ~10 GB; that corresponds to `batch_size: 8`, not to the 16 this
repository ships, which is what the paper's own code used. The fp16 checkpoint saves
download and disk, not VRAM — every parameter is cast to fp32 at load.

## Install

```bash
git clone https://github.com/gh-BumsooKim/ConvArt.git
cd ConvArt

conda create -n convart python=3.10 -y
conda activate convart

# PyTorch first, matched to your CUDA version
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Weights

ConvArt runs on top of **Zero123-XL**. Nothing needs doing: on the first run it pulls a
pruned fp16 mirror (~2 GB) from
[`BumsooKim00/ConvArt-weights`](https://huggingface.co/BumsooKim00/ConvArt-weights)
and caches it.

For the official fp32 checkpoint instead (~15 GB, straight from the authors):

```bash
python tools/download_weights.py          # -> weights/zero123-xl.ckpt
```

Already have a copy elsewhere? Point at it rather than moving it — a local file
always wins over the mirror:

```bash
export CONVART_CKPT=/data/checkpoints/zero123-xl.ckpt
```

The official checkpoint carries EMA shadow weights and training state in fp32. That is
what the mirror strips; to make your own:

```bash
python tools/prune_checkpoint.py weights/zero123-xl.ckpt   # -> ~2 GB, fp16
```

Sampling still runs in fp32 either way; only the stored weights shrink.

> **Before you re-host either file**, read [`NOTICE.md`](NOTICE.md). The Zero123 *code*
> is MIT, but `zero123-xl.ckpt` has no licence statement anywhere upstream, and the
> authors' own model card says the model is for research use only. The mirror above is
> a mirror: it grants no licence of its own and carries the upstream terms.

## Run

```bash
python scripts/run_pair.py assets/examples/globe_8ball/01.png \
                           assets/examples/globe_8ball/02.png
```

This writes `outputs/globe_8ball/` with one PNG per condition weight, a contact sheet
`candidates.png`, the two preprocessed inputs, and `run.json` recording the seed and
every hyper-parameter used.

`assets/examples/` carries one pair from each of the five domains the paper evaluates —
vector art, product, creature, logo and typography — so a single batch run exercises
the whole range. See [`NOTICE.md`](NOTICE.md) for where each pair comes from and under
what terms.

Override any config key inline:

```bash
python scripts/run_pair.py a.png b.png --seed 42 sampling.num_candidates=8
```

A whole directory of pairs, loading the backbone once:

```bash
python scripts/batch_pairs.py --pairs-dir assets/examples --out outputs/batch
```

### Interactive

```bash
python app.py        # http://127.0.0.1:7860
```

![interface](assets/docs/interface.png)

The first request for a pair fits an adapter; after that the same pair only samples,
and the condition weight can be moved one value at a time. Clicking an example shows a
sweep stored in the repository, so it costs no GPU time at all — regenerate those with
`python tools/precompute_examples.py`.

The same `app.py` is the entry point for a Hugging Face Space and detects ZeroGPU on its
own — see [`spaces/DEPLOY.md`](spaces/DEPLOY.md).

### As a library

Run from a clone — the defaults live in `configs/`, and `pip install -e .` keeps that
link intact.

```python
from convart import load_config
from convart.pipeline import ConvArtPipeline

pipeline = ConvArtPipeline.from_config(load_config())   # loads the backbone once

result = pipeline.run("a.png", "b.png", seed=42)
result.save("outputs/a_plus_b")

midpoint = result.at(0.5)       # [3, 256, 256] in [0, 1]
```

The backbone is frozen and loaded once; each `run` fits its own adapter and removes it
afterwards, so one process can serve many pairs.

## How it works

| Stage | Where | What happens |
| --- | --- | --- |
| Orthogonal spherical conditioning | `convart/conditioning.py` | `x₁ → φ = 0`, `x₂ → φ = δ`, with `δ = π/2`. The condition weight `v` interpolates `(θ, φ, r)` between them. |
| Per-instance tuning | `convart/pipeline.py` · `tune` | Rank-12 LoRA on `CrossAttention` + `GEGLU`, 60 steps of Adam at 1e-3, ε-prediction loss with `v` drawn from `{0, 1}`. |
| Inference exploration | `convart/pipeline.py` · `sample` | DDIM `T = 50`, `η = 1.0`, classifier-free guidance `ω = 3.0`. At each step one of the two inputs is drawn as the conditioning view, so neither dominates. |

Everything above comes from `configs/convart.yaml`, which holds the settings reported in
the paper.

```
app.py                Gradio interface (also the Hugging Face Space entry point)
convart/
  conditioning.py     v  ->  spherical configuration
  pipeline.py         ConvArtPipeline: tune, sample, run
  data.py             tuning pairs and candidate sweeps
  config.py           config layering and weight resolution
  backbone/zero123.py frozen backbone, injectable LoRA
  ldm/                vendored Zero123 latent-diffusion code (see NOTICE.md)
assets/examples/      one input pair per design domain
configs/              convart.yaml (paper defaults), zero123-xl.yaml (architecture)
scripts/              run_pair, batch_pairs, ablate_delta
tools/                download_weights, prune_checkpoint, precompute_examples
spaces/               Hugging Face Space README, requirements and staging script
```

## Configuration

Nothing machine-specific is baked into the source. `configs/convart.yaml` is overridden,
in increasing order of priority, by:

1. `configs/local.yaml` — git-ignored; copy `configs/local.example.yaml`,
2. environment variables,
3. `key=value` arguments on the command line.

| Variable | Sets |
| --- | --- |
| `CONVART_CKPT` | local checkpoint path |
| `CONVART_WEIGHTS_REPO` | model repo to pull the checkpoint from (default: the mirror) |
| `CONVART_WEIGHTS_FILE` | filename within that repo |
| `CONVART_OUTPUT_DIR` | where runs are written |
| `HF_TOKEN` | only needed for a private or gated weight repo |

Tokens are read from the environment and never written to a config file.

## Reproducing the ablation

The paper varies only the tuning offset `δ` and keeps everything else fixed. Each offset
gets its own adapter; each model then generates the midpoint `v = 0.5`, whose actual
conditioning angle is `δ/2`.

```bash
python scripts/ablate_delta.py --pairs-dir /path/to/pairs --out outputs/ablation
```

It reports CLIP similarity to both inputs — mean `s̄` (higher is better) and imbalance
`|s₁ − s₂|` (lower is better) — for `δ ∈ {π/4, π/2, 3π/4, π}`. Only the orthogonal
offset gives a coherent, balanced hybrid.

## Limitations

The model sometimes elaborates textures into clutter the source conventions never had,
and exact structural fidelity remains hard for typography and logo design. ConvArt suits
domains that tolerate stylistic variation.

## Citation

```bibtex
@inproceedings{kim2026convart,
  title     = {Convention-Aware Creative Synthesis via Diffusion for Design Domains},
  author    = {Kim, Bumsoo and Seo, Sanghyun},
  booktitle = {SIGGRAPH Asia 2026 Technical Communications (SA '26)},
  year      = {2026},
  articleno = {52},
  location  = {Kuala Lumpur, Malaysia},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  numpages  = {4},
  doi       = {10.1145/3829339.3847844},
  url       = {https://doi.org/10.1145/3829339.3847844}
}
```

## Licence

ConvArt's own code is MIT (see [`LICENSE`](LICENSE)). The vendored
[Zero123](https://github.com/cvlab-columbia/zero123) and
[iFusion](https://github.com/chinhsuanwu/ifusion) code is MIT and
[lora](https://github.com/cloneofsimo/lora) is Apache-2.0; their texts are in
[`licenses/`](licenses/). The **model weights are licensed separately and are not
redistributed here** — see [`NOTICE.md`](NOTICE.md), which also covers the example
inputs. The paper is published by ACM under CC BY 4.0.

## Acknowledgements

Built on [Zero123](https://github.com/cvlab-columbia/zero123),
[iFusion](https://github.com/chinhsuanwu/ifusion) and
[lora](https://github.com/cloneofsimo/lora). Kudos to those authors.
