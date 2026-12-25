# Dish milestone 1

Pair THINGS-EEG2 photos with person 1 preprocessed EEG, cache DINOv2 small
class-token features, and run Experiment 0.

This milestone does not build the dish. It does not use MNIST, digits, or any
stand-in image set.

## License

The image set `LICENSE.txt` comes from THINGS / THINGS-EEG2. Database materials
are CC BY 2.0 with citation. Object images remain copyright of their owners and
are available for research purposes only. Do not commit or redistribute the
photos, EEG files, cached features, or access tokens.

Cite:

- Gifford et al., 2022, NeuroImage. A large and rich EEG dataset for modeling
  human visual object recognition.
- Hebart et al., 2019. THINGS: A database of 1,854 object concepts and more
  than 26,000 naturalistic object images.

## Setup

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py --config configs/milestone1.yaml
python3 scripts/run_milestone1.py --config configs/milestone1.yaml
python3 -m pytest tests
```

Encoder choice lives in `configs/milestone1.yaml`. DINOv3 is wired as a
swappable encoder and is not used until access is available. Hugging Face
tokens are read from the environment only.

Photos, EEG, and caches stay under `data/`, which is gitignored.
