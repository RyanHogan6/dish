# Teaching a simulated dish of neurons with DINOv3 and human EEG

Updated brief from Ryan H, 25 Dec 2026. Build one milestone at a time and stop at each check.

## Decisions for milestone 1

- Download approved: THINGS-EEG2 person 1 (`sub-01.zip`, 17-channel preprocessed EEG) plus the image set. About 1.74 GB from OSF.
- Encoder for now: DINOv2 small (`facebook/dinov2-small` or the equivalent small DINOv2). Ryan has requested DINOv3 access. Keep the encoder swappable and record which one was used. Do not hard-code any token.
- Do not use MNIST, scikit-learn digits, or any other stand-in image set.
- Do not build the dish yet.
- Do not commit or repost the photos, EEG, or tokens.

## 1. The short version

We want to know whether a network of spiking neurons, standing in for living neurons in a dish, can be taught to respond usefully to images, rather than only passing the signal along.

- What the dish sees: a photo, turned into numbers by a small vision transformer (DINOv3 ViT-S), then into pulse rates on a grid of 64 electrode pads.
- What teaches it: the real EEG response of people who looked at that same photo. A larger DINOv3 model is a second, alternative teacher.
- What we measure: whether the taught dish beats an untaught dish, a dish taught with scrambled answers, and no dish at all.

Data rule: use the THINGS-EEG2 photos and their matching EEG from the first milestone. Do not use MNIST, scikit-learn digits or any other stand-in image set.

Everything here is software. There are no living cells, and a result from this project is not a result about living cells.

## 2. Why we care

Labs can turn stem cells into neurons, grow them as a thin flat sheet on a grid of electrodes, send pulses in and record the spikes that come out. The question is whether a living network can be taught.

DINOv3 plays the role of the eye and early visual system. EEG is the teacher: how a human brain responded to the same picture. Using both is the dual path.

A proper literature check is required before calling the dual path new.

## 3. The main problem: is the dish only a messenger?

Every score must be compared with the same readout skipping the dish. Related project: https://github.com/veermshah/organoid-reservoir

## 4. Background from a first rough simulation

A small digits simulation is background only. Do not rebuild it or reuse its digits data.

## 5. The data: THINGS-EEG2

- People: 10
- Training images: 16,540 (1,654 concepts, 10 images each, shown 4 times)
- Test images: 200 (200 different concepts, shown 80 times)
- Data: https://osf.io/3jk45/
- Preprocessed EEG component: https://osf.io/anp5v/ (`sub-01.zip`)
- Image set component: https://osf.io/y63gw/ (`training_images.zip`, `test_images.zip`, `image_metadata.npy`, `LICENSE.txt`)
- Authors' code: https://github.com/gifale95/eeg_encoding
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC9771828

Per person, 17 channels, 100 time points, 100 Hz, from 200 ms before the image to 800 ms after. Read the time axis from the file. Use an early window, 70 to 200 ms by default. Average repeats. Training and test concepts do not overlap.

## 6. System design (later milestones)

Photo to encoder to PCA to 64, then pulses, dish, spike counts, linear readout. EEG is the teacher, not an input. PCA, scalers, and regressions fit on training data only.

## 7. Experiments

Experiment 0: ridge regression from the 64 inputs to EEG. Must beat chance on held-out images, and fall to chance when the pairing is shuffled.

## 9. Build plan

1. Pair the photos with the EEG. Download images and one person's preprocessed EEG. Cache encoder features. Build one table: image ID, concept, category, 64 input numbers, 64 EEG target numbers. Run Experiment 0. Check: predicting EEG from the image beats chance on held-out images, and falls to chance when the pairing is shuffled.
2. Untaught dish on the photos. Not this milestone.
3. Dual path. Not this milestone.

If something breaks, debug on 50 of these photos, or on made-up pulse patterns in unit tests. Do not switch datasets.

## 10. Code layout

```
dish/
  configs/
  src/data/          # things_eeg2.py, pairing.py, splits.py
  src/encoders/      # dinov3.py, dinov2.py, pixels.py
  src/stimulus.py
  src/network.py
  src/teaching/
  src/targets.py
  src/readout.py
  src/baselines.py
  src/metrics.py
  scripts/
  tests/
  results/
```

Runs on a Mac. PyTorch with MPS for the encoder when available, CPU otherwise. Every run reproducible from a config and a seed. Keep photos, EEG, and tokens out of git. Test that image and EEG order match. Fit scalers, PCA, and regression on training data only, with leakage tests.

## 12. First prompt

Build milestone 1 only: download the THINGS-EEG2 images and the preprocessed EEG for one person, cache DINOv2 small features (DINOv3 later), and pair each photo with its EEG response. Do not use MNIST or any digits dataset. Fit a ridge regression from the 64 image numbers to the EEG, and show three things: a few photos beside their averaged EEG traces, prediction accuracy over time on held-out photos, and the same plot with the pairing shuffled. Add tests that check the pairing, then stop. Do not build the dish yet.
