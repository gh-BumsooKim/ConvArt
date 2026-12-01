# Third-party notices

ConvArt code is MIT licensed (see `LICENSE`). Everything below carries its own
terms. Full licence texts are in `licenses/`.

## Vendored source

| Path | Upstream | Licence | Text |
| --- | --- | --- | --- |
| `convart/ldm/` (except `lora.py`) | [Zero123](https://github.com/cvlab-columbia/zero123) — latent diffusion, U-Net, VAE, CLIP encoders, DDIM | MIT, © 2023 Computer Vision Lab at Columbia University | [`licenses/zero123-MIT.txt`](licenses/zero123-MIT.txt) |
| `convart/ldm/lora.py` | [cloneofsimo/lora](https://github.com/cloneofsimo/lora) | Apache-2.0 | [`licenses/lora-Apache-2.0.txt`](licenses/lora-Apache-2.0.txt) |
| `convart/pose.py`, pipeline structure | [iFusion](https://github.com/chinhsuanwu/ifusion) | MIT, © 2023 Chin-Hsuan Wu | [`licenses/ifusion-MIT.txt`](licenses/ifusion-MIT.txt) |

Zero123 itself derives from [Stable Diffusion](https://github.com/CompVis/stable-diffusion)
and [threestudio](https://github.com/threestudio-project/threestudio).

### Changes to the vendored code

Import paths were rewritten from `ldm.` to `convart.ldm.` throughout. Every other
edit is marked with a `NOTE (ConvArt)` comment at the site:

- `ldm/util.py` — background-removal helpers removed (`pil_rectangle_crop`,
  `add_margin`, `create_carvekit_interface`, `load_and_preprocess`, and the
  `prepare_inputs` that depended on them).
- `ldm/modules/encoders/modules.py` — `FrozenFaceEncoder`, `FaceClipEncoder` and
  `FaceIdClipEncoder` removed, along with the whole `ldm/thirdp/` tree they
  depended on. The Zero123 config instantiates `FrozenCLIPImageEmbedder` only.
- `ldm/util.py` — `load_model_from_config` now folds in EMA weights only when the
  checkpoint actually carries them, so a pruned checkpoint loads correctly.

`lora.py` is unchanged apart from its import paths.

## Model weights — read this before re-hosting

**ConvArt redistributes no weights.** `tools/download_weights.py` fetches
Zero123-XL from its official location:

    https://zero123.cs.columbia.edu/assets/zero123-xl.ckpt

The licensing of that file is **unresolved**, and it is not as simple as the
code's MIT licence:

- The Zero123 GitHub repository is MIT, but that covers the **source code**. Its
  README makes no licence statement about the checkpoints.
- The authors' own model repository,
  [`cvlab/zero123-weights`](https://huggingface.co/cvlab/zero123-weights), is
  tagged MIT — but it contains only the earlier `105000.ckpt` and `165000.ckpt`.
  **`zero123-xl.ckpt` is not in it**, so that MIT tag does not reach the
  checkpoint this project uses.
- That same model card states the model "is intended for research purposes
  only", which sits awkwardly with an MIT tag, and lists "sharing of copyrighted
  or licensed material in violation of its terms of use" as misuse.
- Third-party Hugging Face mirrors of `zero123-xl.ckpt` label themselves MIT.
  A mirror's self-applied label does not establish the upstream terms.
- Separately, the Objaverse-XL renderings Zero123-XL was trained on are released
  under ODC-By 1.0, with individual objects under their own Creative Commons
  terms.

**What this repository does:** nothing in it contains weights. The demo Space
loads a pruned fp16 copy of the official checkpoint from a separate Hugging Face
model repository, which is a convenience mirror only: same tensors, half the
precision, no additional licence granted by us and none implied. It carries the
upstream terms, whatever those turn out to be, and will be taken down if the
Zero123 authors ask. If you are re-hosting the checkpoint yourself, understand
that you are redistributing a file with no stated licence — ask them first.

## Example inputs

`assets/examples/` holds one pair from each of the five domains the paper
evaluates — vector art, product, creature, logo and typography. Each one also
ships the sweep it produces, so the demo can show a result without spending GPU
time; those were generated with this repository's defaults at seed 42:

| Pair | Domain | Source | Terms |
| --- | --- | --- | --- |
| `globe_8ball` | Vector Art | [OpenMoji](https://openmoji.org) | CC BY-SA 4.0 — attribution and share-alike apply |
| `clock_hourglass` | Product | a 3D emoji icon set | **confirm before release** |
| `cat_leopard` | Creature | watercolour animal art | **confirm before release** |
| `chrome_firefox` | Logo | the Google Chrome and Mozilla Firefox browser marks | **registered trademarks** — see below |
| `blackletter_ar` | Typography | rendered blackletter glyphs, `A` and `R` | typeface *designs* are not copyrightable in the US; the font file may be licensed |

### The logo pair

Google Chrome is a trademark of Google LLC; Firefox is a trademark of the Mozilla
Foundation. Neither organisation is affiliated with this work and neither has
endorsed it. The pair is included because the paper evaluates a Brand Logo domain
and the demo would misrepresent the method without it — the marks are reproduced
to identify the design conventions under study, not to brand anything. If a rights
holder objects, the pair will be removed; everything else in this repository works
without it.

No character artwork from the paper's other brand-adjacent material (game and
anime characters) is included here.
