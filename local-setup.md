# Local setup on a Mac

The cloud machine cannot see your Downloads folder. Run the dish on the Mac, where `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` already is.

Code zip from this project: `docs/dish-code.zip`. It does not include photos, EEG, or weights.

## 1. Unpack the code

```bash
mkdir -p ~/dish-project
cd ~/dish-project
# Download dish-code.zip from this project's Library, then:
unzip ~/Downloads/dish-code.zip
cd dish
```

## 2. Put the DINOv3 weights in place

```bash
mkdir -p data/weights third_party
cp ~/Downloads/dinov3_vits16_pretrain_lvd1689m-08c60483.pth data/weights/
git clone --depth 1 https://github.com/facebookresearch/dinov3.git third_party/dinov3
```

## 3. Install Python packages

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

On a Mac, the encoder will use MPS when it is available.

## 4. Download THINGS-EEG2

This is about 1.74 GB. Keep photos and EEG out of git.

```bash
python3 scripts/download_data.py --config configs/milestone1.yaml
```

## 5. Check the install

```bash
python3 -m pytest tests
```

## 6. Run the dish

```bash
python3 scripts/run_milestone2.py --config configs/milestone2.yaml
```

That caches DINOv3 class-token features, runs the untaught dish, and writes figures under `results/figures/`.
