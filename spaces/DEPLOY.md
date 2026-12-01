# Deploying the demo to Hugging Face

## Space or Model?

**Create a Space.** That is the repository type that runs code and serves a UI; a Model
repository only stores files and its inference widget cannot drive a custom pipeline
like this one. Pick `Gradio` as the SDK — `app.py` at the repository root is already the
entry point.

A **Model repository goes alongside it**, for a different job: somewhere to keep the
pruned checkpoint so the Space downloads 2 GB at start-up instead of pulling 15 GB from
the original host on every rebuild. It holds one file and no code — the Space runs its
own code and only fetches the weights over `hf_hub_download`.

Read `NOTICE.md` before you push it. The Zero123-XL licence terms are not stated
anywhere upstream, so a public mirror is a judgement call: present it as a mirror,
carry the upstream attribution, do not tag it with a licence you cannot grant, and take
it down if the authors ask. `spaces/model-card.md` is written to do exactly that — push
it as the model repository's `README.md`.

So: one Space for the demo, one Model repository for the weights it loads.

## Hardware

Every request fine-tunes an adapter from scratch, which is the expensive part.

At the shipped defaults, tuning peaks at **15.3 GB allocated and 16.2 GB reserved** on
an RTX 3090 (measured, not quoted — see the table in the top-level `README.md`).
Sampling peaks at 6.9 GB, so the adapter fit is what sizes the card.

| Option | Verdict |
| --- | --- |
| CPU basic (free) | Will not work — no GPU. |
| **Nvidia T4 small**, 16 GB | **Not at the defaults** — 16.2 GB reserved will not fit in 16 GB. Set `tuning.batch_size: 8` (10.1 GB, and twice as fast) and it is comfortable. |
| **ZeroGPU** (free) | What this demo runs on. Elastic H200 slices, so memory is not the constraint; each call is time-boxed and the daily quota is small — see below. |
| Nvidia A10G small, 24 GB | Fits the defaults with room to spare. More expensive. |

### ZeroGPU notes

`app.py` requests `CONVART_GPU_DURATION` seconds per call (180 by default). Budget for
tuning plus sampling, not just sampling.

On an unloaded RTX 3090, 60 tuning steps take 68.9 s and 8 candidates a further 11.6 s,
so a cold request is about 80 s of GPU time. A contended or thermally throttled GPU can
double that, and a ZeroGPU slice is shared by construction. Keep `CONVART_MAX_CANDIDATES`
at 8 and raise it only after timing a real run on the hardware you actually get — a
request that overruns its allocation is killed with no result.

ZeroGPU bills **1.5× the duration you request**, and a free account is capped at 120 s
per call, so `CONVART_GPU_DURATION` cannot exceed 80 there.

Two things to watch on a free account:

- A ConvArt request is a *training* run, not a forward pass, and it is long. If a
  request overruns its allocation it is killed with no result, so read the container
  log for the per-call cap your account actually gets and set `CONVART_GPU_DURATION`
  under it.
- The free ZeroGPU quota is a few GPU-minutes per day — a handful of ConvArt runs,
  shared across everyone who visits. The demo will hand out "quota exceeded" once it
  runs dry and recover the next day.

If the demo has to work for anyone who clicks it at any time, the cheap fix is a
Hugging Face PRO subscription (≈$9/month), which raises the per-call cap to 25 minutes
and enlarges the daily ZeroGPU quota. A dedicated always-on T4 is the other way and
costs roughly $290/month — about 30× more — so reach for it only if you need
guaranteed, unqueued capacity rather than more of it.

## Create and push

```bash
# 1. create the Space (sdk: gradio, hardware: ZeroGPU or T4 small)
huggingface-cli login
huggingface-cli repo create ConvArt --type space --space_sdk gradio

# 2. stage the repository with the Space's README and requirements
python spaces/stage_space.py --out /tmp/convart-space

# 3. push
cd /tmp/convart-space
git init -b main
git remote add origin https://huggingface.co/spaces/BumsooKim00/ConvArt
git add -A && git commit -m "ConvArt demo"
git push -u origin main --force
```

## Space settings

Set these under **Settings → Variables and secrets**:

| Name | Kind | Value |
| --- | --- | --- |
| `CONVART_WEIGHTS_REPO` | variable | `BumsooKim00/ConvArt-weights` |
| `CONVART_WEIGHTS_FILE` | variable | `zero123-xl-fp16.ckpt` |
| `CONVART_MAX_CANDIDATES` | variable | `8` |
| `CONVART_GPU_DURATION` | variable | `80` (ZeroGPU only; a free account's 120 s cap is 1.5× this) |
| `HF_TOKEN` | **secret** | only if the weights repository is private (not needed for a public one) |

Leave `CONVART_CKPT` unset on the Space — there is no local checkpoint there, and the
Hub fallback is what you want.

## Uploading the weights

```bash
python tools/prune_checkpoint.py weights/zero123-xl.ckpt     # ~15 GB -> ~2 GB

huggingface-cli repo create ConvArt-weights --type model
huggingface-cli upload BumsooKim00/ConvArt-weights     weights/zero123-xl-fp16.ckpt zero123-xl-fp16.ckpt

# the model card carries the attribution and the licence caveat - push it too
huggingface-cli upload BumsooKim00/ConvArt-weights spaces/model-card.md README.md
```

The Space's own front matter already links the two repositories through its
`models:` entry, so the model card shows up beside the demo.

## First boot

The Space builds, installs requirements, then loads the checkpoint once at start-up —
`app.py` does this eagerly whenever `$SPACE_ID` is set, so the first visitor does not
pay for it. Expect several minutes before the first request is served; watch the build
and container logs. If the Space restarts on every request, the checkpoint is probably not
being found — check the variables above against the container log's `[ConvArt] loading
backbone ...` line.
