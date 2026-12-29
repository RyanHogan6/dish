# Third-party materials

This repository contains Dish source code, configs, tests, and the project
whitepaper. It does **not** redistribute the datasets or model weights used
in the experiments.

## THINGS-EEG2

Photographs and EEG come from THINGS-EEG2. Download them from the official
OSF nodes with `scripts/download_data.py`. Do not commit or repost the
photos, EEG files, cached features, or the original `LICENSE.txt`.

- Dataset: https://osf.io/3jk45/
- Preprocessed EEG: https://osf.io/anp5v/
- Image set: https://osf.io/y63gw/
- Paper: Gifford et al., NeuroImage, 2022

Database materials are CC BY 2.0 with citation. Object images remain
copyright of their owners and are available for research purposes only.

Cite:

- Gifford et al., 2022. A large and rich EEG dataset for modeling human
  visual object recognition.
- Hebart et al., 2019. THINGS: A database of 1,854 object concepts and more
  than 26,000 naturalistic object images.

## DINOv3

The main encoder is DINOv3 ViT-S/16. Clone the official code and download
the weights yourself after accepting Meta's DINOv3 license:

- Code: https://github.com/facebookresearch/dinov3
- Weights: https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
- Checkpoint used here: `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`

DINOv3 code and weights are **not** covered by this repository's MIT license.

## DINOv2

Milestone 1 can use `facebook/dinov2-small` from Hugging Face. That model
has its own license.

## Everything here is software

The "dish" is a simulated 16×16 Izhikevich sheet. A result from this project
is not a result about living cells.
