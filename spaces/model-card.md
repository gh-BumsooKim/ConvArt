---
license: other
license_name: zero123-xl-upstream-terms
license_link: https://github.com/cvlab-columbia/zero123
pipeline_tag: image-to-image
tags:
  - diffusion
  - zero123
  - convart
  - siggraph-asia-2026
---

# ConvArt weights

Weights for **ConvArt**, SIGGRAPH Asia 2026 Technical Communications.

[Project page](https://bumsookim00.com/ConvArt/) · [Paper](https://doi.org/10.1145/3829339.3847844) · [Code](https://github.com/gh-BumsooKim/ConvArt) · [Demo](https://huggingface.co/spaces/BumsooKim00/ConvArt)

A **pruned fp16 copy of Zero123-XL**, mirrored here so the
[ConvArt Space](https://huggingface.co/spaces/BumsooKim00/ConvArt) can load 2 GB at
start-up instead of pulling 15 GB from the original host on every rebuild.

| | |
| --- | --- |
| File | `zero123-xl-fp16.ckpt` (~2 GB) |
| Upstream | [`zero123-xl.ckpt`](https://zero123.cs.columbia.edu/assets/zero123-xl.ckpt), Zero123-XL by the Columbia Computer Vision Lab |
| Changes | EMA shadow weights folded into the parameters, optimizer and training state dropped, tensors cast to fp16 |
| Produced by | [`tools/prune_checkpoint.py`](https://github.com/gh-BumsooKim/ConvArt/blob/main/tools/prune_checkpoint.py) |

No weights were trained, fine-tuned or otherwise modified here beyond that
mechanical reduction. ConvArt fits a small per-pair LoRA adapter at inference time
and discards it; nothing in this repository contains one.

Sampling still runs in fp32 — only the stored tensors are halved.

## Licence

**This is a mirror, and we grant no licence of our own.** The Zero123 *source code*
is MIT, but that covers the code. The authors make no licence statement about
`zero123-xl.ckpt`: it is not present in their
[`cvlab/zero123-weights`](https://huggingface.co/cvlab/zero123-weights) repository,
so the MIT tag there does not reach this file, and the model card on that repository
states the model "is intended for research purposes only".

So: treat this file as research-use material under whatever terms the Zero123
authors intend, not as MIT. This mirror exists for convenience and will be removed
if they ask. If you need certainty, fetch the checkpoint from
[its official location](https://zero123.cs.columbia.edu/assets/zero123-xl.ckpt)
instead — ConvArt's `tools/download_weights.py` does exactly that.

Zero123-XL was trained on Objaverse-XL renderings, released under ODC-By 1.0 with
individual objects under their own Creative Commons terms.

## Citation

```bibtex
@inproceedings{kim2026convart,
  title     = {Convention-Aware Creative Synthesis via Diffusion for Design Domains},
  author    = {Kim, Bumsoo and Seo, Sanghyun},
  booktitle = {SIGGRAPH Asia 2026 Technical Communications (SA '26)},
  year      = {2026},
  articleno = {52},
  doi       = {10.1145/3829339.3847844}
}
```

Please also cite [Zero-1-to-3](https://github.com/cvlab-columbia/zero123), whose
checkpoint this is.
