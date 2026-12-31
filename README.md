# Dish

Can a simulated sheet of spiking neurons carry a modern visual code?

This repository is the public release of that study. A photograph from
THINGS-EEG2 is encoded by frozen DINOv3, squeezed into 64 electrode-pulse
amplitudes, played into a 16×16 Izhikevich dish, and read out from the
spikes. The cells stay frozen. The question is whether the picture is still
there after the dish, and which part of the pipeline decides that.

The whitepaper is in [`paper/`](paper/README.md):
[HTML](paper/dish-whitepaper.html) ·
[PDF](paper/dish-whitepaper.pdf) ·
[figures](paper/figures/).
GitHub’s PDF preview often stays blank; open the HTML paper or download the
PDF. Every published score is listed in [`docs/CLAIMS.md`](docs/CLAIMS.md).

![Dish architecture from photograph through DINOv3, pulses, dish, and readout](paper/figures/architecture.png)

**This is software.** There are no living cells here, and a result from
this project is not a result about living cells.

## What was found

Held-out DINOv3 recovery on the 200 concept-disjoint test photographs:

| Stage | Dish recovery |
| --- | --- |
| Class-token Poisson dish, EEG target | 0.009 (no-dish 0.360) |
| Clean 8×8 amplitude pulses, no dish | 0.346 |
| Untaught dish, amplitude code, 5 wirings | 0.272 |
| Two-layer adapter trained for the dish | 0.332 |
| Same adapter trained with no dish | 0.338 |

The dish can carry the code once the pulses are an amplitude image of the
DINOv3 features. Teaching the synapses with the tested surrogate-gradient
rules did not help. Learning the 64 pulse values did. The adapter gain
transferred across wirings and did not require a dish-specific code.

On independent targets, DINOv3 also kept more EEG through the dish than a
convolutional VAE: 0.325 versus 0.077 after the dish, from 0.490 versus
0.175 before it.

Limits, stated plainly:

- The cells were not taught.
- The dish carries a picture; a compression test failed.
- Far-side carry reached 0.156 and missed the 0.173 mark.
- Clean pulses recover the 64-d target at only 0.346 when components are
  equally weighted. The leading components are recovered much more
  accurately; the variance-weighted score is 0.837.

## Open in Cursor and install

1. Download or clone this repository.
2. Open the folder in Cursor.
3. Ask Cursor to set up the project, or run:

```bash
bash scripts/setup.sh
```

That command creates `.venv`, installs Python packages, clones the DINOv3
code, and runs the unit tests. It does not download the dataset or the
DINOv3 weights.

Then finish the two licensed downloads:

```bash
source .venv/bin/activate

# THINGS-EEG2 photos + sub-01 EEG, about 1.74 GB, from the official OSF nodes
python scripts/download_data.py --config configs/milestone1.yaml

# DINOv3 ViT-S/16 weights, after accepting Meta's license:
# https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
# Save as data/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth

python scripts/check_setup.py
```

Python 3.10 or newer is required. On a Mac, the encoder uses MPS when it
is available.

## Run an experiment

```bash
source .venv/bin/activate
python -m pytest tests
python scripts/run_milestone1.py --config configs/milestone1.yaml
python scripts/run_adapter_stage3.py --config configs/adapter.yaml
```

Milestone 1 pairs the photos with EEG and checks that a ridge readout
beats a shuffled pairing. Later scripts live in `scripts/` and read their
settings from `configs/`. PCA, scalers, and readouts are fit on training
photographs only.

Unit tests do not need the photographs. Pairing tests skip until the data
are downloaded.

## Modal A10

Encoder extraction and the multi-wiring dish runs are slow on a laptop.
Optional remote path:

```bash
modal setup
python scripts/run_modal.py upload
python scripts/run_modal.py smoke --full
python scripts/run_modal.py adapter_stage3 --full
python scripts/run_modal.py download
python scripts/run_modal.py round1_upload
python scripts/run_modal.py round1
```

`round1` reproduces sub-01 first, then runs the ten-subject stage only if
that check passes, writes Gate 1, and stops. It does not start Round 2.
Progress: `modal app logs dish`.

`configs/modal.yaml` holds the app name, GPU, and volume. Modal tokens stay
in `modal setup` or `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`. Do not commit
them. Photos and EEG uploaded to a private Modal volume still stay out of
git.

## What is not in this repository

| Kept out | Why |
| --- | --- |
| THINGS-EEG2 photos and EEG | Copyright / research-only images; download from OSF |
| Cached features and spike dumps | Regenerable, and derived from those photos |
| DINOv3 weights and code | Meta license; cloned or downloaded at setup |
| Tokens, `.env`, Modal credentials | Secrets |

See [`NOTICE.md`](NOTICE.md) for citations and license boundaries.

## Layout

```
configs/     experiment settings
src/         dish, encoders, adapter, VAE, readout
scripts/     setup, download, experiment runners
tests/       pairing, leakage, dish, adapter, VAE
paper/       whitepaper PDF, HTML, figures, and a GitHub-readable index
docs/        claim-to-result map
results/published/   compact score summaries, no photos
```

## Citation

If you use this code or the reported scores, cite the whitepaper and
THINGS-EEG2. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

- Gifford et al., 2022. A large and rich EEG dataset for modeling human
  visual object recognition. *NeuroImage*.
- Hebart et al., 2019. THINGS: A database of 1,854 object concepts and
  more than 26,000 naturalistic object images.
- Siméoni et al., 2025. DINOv3.

## License

Dish source code is MIT. See [`LICENSE`](LICENSE). Dataset images, EEG,
and DINOv3 remain under their original terms.
