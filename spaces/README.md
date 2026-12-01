---
title: ConvArt
emoji: 🎨
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
models:
  - BumsooKim00/ConvArt-weights
short_description: Blend two designs while keeping the conventions of each
tags:
  - diffusion
  - generative-design
  - creative-synthesis
  - siggraph-asia-2026
---

# ConvArt

**Convention-Aware Creative Synthesis via Diffusion for Design Domains**
SIGGRAPH Asia 2026, Technical Communications

Bumsoo Kim, Sanghyun Seo — Chung-Ang University

[Project page](https://bumsookim00.com/ConvArt/) ·
[Paper](https://doi.org/10.1145/3829339.3847844) ·
[Code](https://github.com/gh-BumsooKim/ConvArt)

Upload **two designs**. ConvArt fits a small adapter to that pair alone, placing the two
inputs on orthogonal axes of a spherical conditioning space so neither overwrites the
other, then sweeps the condition weight `v` to produce a family of blended candidates.
`v = 0` and `v = 1` reproduce the inputs; everything between and beyond is a design
neither input had.

Each request fine-tunes from scratch, so expect roughly a minute of compute per pair.

This Space runs on top of [Zero123-XL](https://github.com/cvlab-columbia/zero123),
whose weights are loaded at start-up and are **not** redistributed as part of it.
The five example pairs cover one design domain each — vector art, product, creature, logo
and typography. Their sources and terms are listed in `NOTICE.md`; the logo pair reproduces
registered trademarks of their respective owners, who are not affiliated with this work.
The `license: mit` above refers to this Space's own code.
