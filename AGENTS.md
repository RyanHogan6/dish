# Agent notes for Dish

This is a research simulation. The dish is software, not living tissue.

## First-time setup

If `.venv` is missing, or the user asks to install or get set up, run:

```bash
bash scripts/setup.sh
```

That creates `.venv`, installs `requirements.txt`, clones DINOv3 into
`third_party/dinov3`, and runs the unit tests. It does **not** download
THINGS-EEG2 or DINOv3 weights unless asked.

Data download, after the user agrees:

```bash
source .venv/bin/activate
python scripts/download_data.py --config configs/milestone1.yaml
```

DAVIS 2017, desktop only, after the user agrees. Do not download it in the cloud.
Raw frames may be uploaded from the desktop to the Modal volume `dish-data`
for this run. Do not copy raw DAVIS into the Agent Store or the cloud checkout.

```bash
source .venv/bin/activate
python scripts/download_davis.py
python scripts/run_modal.py davis_upload
python scripts/run_modal.py davis_continuous
```

DINOv3 weights must be obtained by the user from Meta after accepting the
DINOv3 license. Place
`dinov3_vits16_pretrain_lvd1689m-08c60483.pth` in `data/weights/`.

## Rules

- Use THINGS-EEG2 photos and EEG. Do not switch to MNIST, digits, or other stand-in image sets.
- Exception: DAVIS 2017 may be used only for the continuous real-video dish experiment. EEG claims stay on THINGS-EEG2. GOT-10k and other video sets stay disallowed.
- Fit PCA, scalers, and ridge readouts on training photographs only. For the DAVIS continuous-video experiment, fit them on DAVIS training sequences only.
- Keep photos, EEG, video frames, caches, weights, and tokens out of git.
- DAVIS frames may be uploaded from the desktop to the Modal volume `dish-data` only. Do not copy raw DAVIS into the Agent Store or the cloud checkout.
- Read Hugging Face and Modal tokens from the environment only.
- Do not commit `data/`, `results/` dumps, `.venv`, or `third_party/`.
- Prefer the published claims in `docs/CLAIMS.md` and `paper/dish-whitepaper.pdf`. Do not invent scores.

## Useful commands

```bash
source .venv/bin/activate
python -m pytest tests
python scripts/check_setup.py
python scripts/run_milestone1.py --config configs/milestone1.yaml
python scripts/run_adapter_stage3.py --config configs/adapter.yaml
```

Heavy runs can go to Modal. Tokens stay in `modal setup` or the environment.
See the README.
