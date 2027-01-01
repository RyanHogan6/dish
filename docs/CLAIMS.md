# Supported claims

Scores are Pearson *r* unless noted. Chance is near zero. All photographs
and EEG are THINGS-EEG2, subject `sub-01`. The 200 test photographs come
from 200 concepts that do not appear in training. PCA, scalers, and ridge
readouts are fit on training photographs only.

The files in `results/published/` are the compact summaries behind these
numbers. They contain no photographs, EEG traces, or spike dumps.

## What the experiments support

| Claim | Score | Source |
| --- | --- | --- |
| DINOv2 64-d features predict held-out EEG | window mean *r* = 0.344; shuffled *r* = −0.025 | `experiment0_summary.json` |
| Untaught class-token Poisson dish loses the EEG code | dish *r* = 0.009; no-dish *r* = 0.360 | `milestone2_summary.json` |
| Teaching that dish with EEG or DINOv3 did not help | taught EEG *r* ≤ 0.016 | `milestone3_summary.json` |
| Clean 8×8 DINOv3 pulses recover their own 64-d code | *r* = 0.346 equal-weighted; 0.837 variance-weighted | `pulse_component_audit.json` |
| Amplitude code, untaught dish, 5 wirings × 3 noise seeds | mean *r* = 0.272; min *r* = 0.260; all above 0.173 | `noise_audit_summary.json` |
| Two-layer dish adapter beats PCA on the official test set | PCA 0.272; dish adapter 0.332; no-dish adapter 0.338 | `adapter_stage3_summary.json` |
| Same spikes, EEG never used in adapter training | PCA 0.325; dish adapter 0.353 | `adapter_stage3_summary.json` |
| Adapter gain is not wiring-specific | dish adapter did not beat the no-dish adapter | `adapter_stage3_summary.json` |
| Picture information crosses the sheet only with recurrence | right quarter 0.156 normal; ≈ 0.000 with connections cut | `side_carry_summary.json` |
| DINOv3 keeps more EEG through the dish than a repaired VAE | no-dish / dish: DINOv3 0.490 / 0.325; VAE 0.175 / 0.077 | `vae_repair_score_summary.json` |

The clean-pulse score of 0.346 is an equal-weighted mean over 64 PCA
targets. The first few components are recovered almost perfectly; later
components are weak. A variance-weighted mean is 0.837.

## Ten-subject extension (Rounds 1–3b and 2×2 packaging control)

All ten THINGS-EEG2 subjects (`sub-01` through `sub-10`) were evaluated on
the same 200 concept-disjoint test photographs using the 70–200 ms occipital
EEG window. PCA, scalers, and ridge readouts were fit on training
photographs only. Spearman-Brown split-half noise ceilings spanned
0.6002–0.8254 (mean 0.7121: `sub-01` 0.6915, `sub-02` 0.6532, `sub-03`
0.7375, `sub-04` 0.7395, `sub-05` 0.7320, `sub-06` 0.7068, `sub-07` 0.7116,
`sub-08` 0.8254, `sub-09` 0.6002, `sub-10` 0.7230). Dish conditions ran on
5 wirings × 3 noise seeds = 15 paired runs per recurrence mode (150 paired
seed comparisons across 10 subjects).

### Phase 0 fast-scorer parity

- Batched window-only Ridge (`PrecomputedRidge`) matched `sklearn.Ridge` to
  `max_abs_diff = 1.95e-06` (exact `1.954e-06`, tolerance `<= 1e-5`) across
  90 cached Round 1 spike runs (114 comparisons against
  `sub01_reproduction.json` and `round1_subjects.json`).

### Round 1 (Gate 1a and Gate 1b)

- **`sub-01` reproduction (PASS)**: DINOv3 reproduced 0.4900 no-dish and
  0.3251 after-dish (`connections_on`, run range 0.3094–0.3382).
- **Gate 1a — full 64-d raw EEG *r* (PASS)**: DINOv3 beat both the repaired
  VAE and pixel PCA on 10/10 subjects and on the subject-average response.
  - Subject average (no-dish / `connections_on`): DINOv3 0.5784 / 0.3935
    (68.0% kept) vs VAE 0.2214 / 0.1024 (46.3%) and pixel PCA 0.1973 /
    0.1342 (68.0%).
  - 10-subject mean (no-dish / `connections_on`): DINOv3 0.4598 / 0.2925
    (63.6% kept, 10/10 after-dish wins) vs VAE 0.1718 / 0.0675 (39.3%) and
    pixel PCA 0.1508 / 0.0924 (61.2%).
  - Leave-one-subject-out 10-subject mean (no-dish / `connections_on`):
    DINOv3 0.2970 / 0.2040 vs VAE 0.1078 / 0.0518 and pixel PCA 0.0937 /
    0.0677.
- **Gate 1b — matched-score kept fraction (PASS, with trim confound)**:
  DINOv3 kept a larger fraction through the dish on 10/10 subjects (10-subj
  mean 83.3% vs VAE 43.0% and pixel PCA 61.2%; `connections_on` *r* 0.1323
  from 0.1588 vs 0.0670 from 0.1568 and 0.0923 from 0.1508). However,
  matching by trimming PCA width collapsed DINOv3 to *k* = 1 against *k* =
  54 (VAE) and *k* = 64 (pixel PCA) and still missed the 0.02 validation
  tolerance (`within_tolerance: false`, `matched_span = 0.0479`, `sub-01`
  validation *r* = 0.1237 vs 0.0758 and 0.0766). Gate 1b therefore does not
  separate encoder quality from low-dimensional pulse rank.
- **Recurrence hurt static carry-through on 10/10 subjects**: in full 64-d,
  `connections_off > connections_on` on 10/10 subjects for every encoder.
  10-subject mean `Δ(on − off)` was −0.0985 for DINOv3 (0.2925 vs 0.3910),
  −0.0578 for VAE (0.0675 vs 0.1254), and −0.0501 for pixel PCA (0.0924 vs
  0.1424).

### Round 2 (Gate 2 — no-dish encoder-family and width selection)

Seven encoders across four families were swept before the dish over
*k* ∈ {16, 32, 64, 128, 256} (`lab_vae` capped at *k* ≤ 64). **Verdict:
PASS** (`round3_allowed: true`). Both diagnostic stops were OK: 7/7
encoders varied by ≥ 0.02 ceiling-normalized, and max *r* / ceiling was
0.8025 ≤ 1.00.

| Rank | Encoder | Family | Peak *k* | Peak *r* / ceiling | Peak raw *r* | *k*_sat | *k* = 64 raw *r* (*r*/ceil) | *k* = 128 raw *r* (*r*/ceil) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `dinov3_vits16` | `pretrained_transformer` | 128 | 0.7281 | 0.5165 | 128 | 0.5061 (0.7140) | 0.5165 (0.7281) |
| 2 | `dinov3_convnext_tiny` | `convolutional` | 256 | 0.6487 | 0.4610 | 128 | 0.4366 (0.6146) | 0.4567 (0.6429) |
| 3 | `clip_vit_b32` | `pretrained_transformer` | 256 | 0.5236 | 0.3724 | 64 | 0.3684 (0.5181) | 0.3718 (0.5226) |
| 4 | `resnet50` | `convolutional` | 128 | 0.4858 | 0.3457 | 128 | 0.3374 (0.4744) | 0.3457 (0.4858) |
| 5 | `sd_vae` | `pixel_reconstruction_vae` | 64 | 0.3717 | 0.2638 | 64 | 0.2638 (0.3717) | 0.2590 (0.3644) |
| 6 | `lab_vae` | `pixel_reconstruction_vae` | 64 | 0.2477 | 0.1756 | 64 | 0.1756 (0.2477) | — (capped *k* ≤ 64) |
| 7 | `pixel_pca` | `raw_pixels` | 32 | 0.2249 | 0.1589 | 16 | 0.1499 (0.2114) | 0.1372 (0.1932) |

Both the DINOv3 self-supervised objective and the ViT architecture
contributed to no-dish EEG alignment: on ConvNets of similar scale,
`dinov3_convnext_tiny` (0.6487) beat supervised `resnet50` (0.4858) by
+16.3 pp (+0.1629) of noise ceiling (and beat `clip_vit_b32` by +12.5 pp);
within DINOv3, `dinov3_vits16` (0.7281) beat `dinov3_convnext_tiny`
(0.6487) by +7.9 pp (+0.0794). Finalists `dinov3_vits16` and
`dinov3_convnext_tiny` advanced to Round 3a at *k* ∈ [64, 128].

### Round 3a (*k* ∈ [64, 128] carry-through) and *k* = 64 2×2 packaging control

- **`sub-01` *k* = 64 sanity check (PASS)**: `dinov3_vits16_k64`
  (`connections_on`) reproduced 0.325130 (run range 0.309421–0.338168,
  within Round 1 spread [0.309355, 0.338311]).
- ***k* = 128 choked the 256-neuron sheet**: expanding from 8 pads to 16
  pads × 8 frames required dropping `pulse_amplitude` from 36.0 to 12.0
  (val-only calibration) to keep firing near ~1.9 spikes/bin (1.875 ViT,
  1.877 ConvNeXt). At *k* = 128, `connections_on` collapsed to 27.3% kept
  (*r* = 0.1407 from 0.5162 no-dish) for ViT and 30.2% kept (*r* = 0.1377
  from 0.4544 no-dish) for ConvNeXt (`connections_off`: 48.9% / 0.2526 ViT;
  47.8% / 0.2173 ConvNeXt).
- **Symmetric *k* = 64 2×2 packaging control (verdict: PACKAGING)**: in the
  initial Round 3a *k* = 64 comparison, `dinov3_vits16` packaged with
  `site_pulse_transform` kept 63.6% (*r* = 0.2925) vs 45.6% (*r* = 0.1991)
  for `dinov3_convnext_tiny` packaged with `pca_minmax` (150/150 paired seed
  wins; 65.5% / *r* = 0.2787 even after equal-*k* = 64 Gaussian pulse noise
  `sigma = 0.05` matched validation no-dish scores). Crossing both factors
  (`{dinov3_vits16, dinov3_convnext_tiny} × {site_pulse_transform,
  pca_minmax}`, 8 pads × 8 frames, `amp = 36.0`, firing 1.909–1.915 on /
  0.192–0.198 off) separated packaging from architecture cleanly:

| Cell (*k* = 64) | Architecture | Packaging | Eff. rank | No-dish *r* (*r*/ceil) | `connections_on` *r* (kept) | `connections_off` *r* (kept) | Δ(on−off) | Avg `on` *r* (kept) |
| --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| `dinov3_vits16_k64` | `dinov3_vits16` | `site_pulse_transform` | 15.11 | 0.4598 (0.6491) | 0.2925 (63.6%) | 0.3910 (85.0%) | −0.0985 | 0.3935 (68.0%) |
| `dinov3_vits16_pca_k64` | `dinov3_vits16` | `pca_minmax` | 60.62 | 0.5060 (0.7138) | 0.2552 (50.4%) | 0.3987 (78.8%) | −0.1436 | 0.3480 (54.7%) |
| `dinov3_convnext_tiny_site_k64` | `dinov3_convnext_tiny` | `site_pulse_transform` | 11.25 | 0.3524 (0.4967) | 0.2391 (67.8%) | 0.3013 (85.5%) | −0.0621 | 0.3252 (72.9%) |
| `dinov3_convnext_tiny_k64` | `dinov3_convnext_tiny` | `pca_minmax` | 55.95 | 0.4361 (0.6140) | 0.1991 (45.6%) | 0.3280 (75.2%) | −0.1289 | 0.2752 (50.4%) |

- **Pulse packaging — not ViT-vs-ConvNeXt architecture — drove the *k* = 64
  survival gap**: the +18.0 pp diagonal gap in `connections_on` kept
  fraction decomposed into **+17.7 pp Packaging main effect** (300/300
  paired seed wins: +13.2 pp, 150/150 within ViT; +22.2 pp, 150/150 within
  ConvNeXt) and **+0.3 pp Architecture main effect** (−4.2 pp, 16/150 under
  `site_pulse_transform`; +4.8 pp, 131/150 under `pca_minmax`; interaction
  −9.0 pp).
- **Rank reversal through the recurrent dish**: lower-effective-rank
  `site_pulse_transform` (eff. rank 11.25–15.11; top-8 PCs 66.1%–72.6% of
  variance) scored lower than `pca_minmax` (eff. rank 55.95–60.62; top-8 PCs
  17.4%–20.5%) before the dish (−0.0649 main effect), yet beat `pca_minmax`
  in **raw after-dish EEG *r*** for both ViT (0.2925 vs 0.2552, +0.0373,
  140/150 seeds, 9/10 subjects) and ConvNeXt (0.2391 vs 0.1991, +0.0400,
  148/150 seeds, 10/10 subjects; +0.0386 main effect).
- **ViT retains its raw after-dish lead under both packagings**: holding
  packaging fixed, ViT-S/16 beat ConvNeXt-Tiny on 10/10 subjects in raw
  `connections_on` EEG *r* (+0.0547 main effect: +0.0533, 150/150 under
  `site_pulse_transform`; +0.0561, 149/150 under `pca_minmax`), carrying
  through its +0.0886 no-dish lead.

### Round 3b (Gate 3b — 8-photo post-offset memory curve, 0–1000 ms)

- **Verdict: FAIL** (`round3c_allowed: false`, `network_level_memory:
  false`, `passing_delays_ms: []`; Gate 3c scaling was not started).
  Shuffled-label control was OK (0.1200–0.1275 vs 0.1250 chance).

| Delay (ms) | Photo `on` acc (95% CI) | Photo `off` acc | Δ_rec (`on − off`) | Photo `on` spikes/bin | Random `on` acc (95% CI) | Random `off` acc |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 0 | 69.75% [62.93%, 76.57%] | 12.88% | +56.87 pp (5/5) | 0.5132 | 81.75% [73.49%, 90.01%] | 11.75% |
| 50 | 16.50% [12.64%, 20.36%] | 11.87% | +4.62 pp (2/5) | 0.0002 | 23.50% [20.23%, 26.77%] | 12.13% |
| 100 | 12.50% [10.52%, 14.48%] | 12.75% | −0.25 pp (0/5) | 0.0001 | 11.50% [9.89%, 13.11%] | 12.00% |
| 300 | 12.37% [10.22%, 14.53%] | 12.50% | −0.12 pp (0/5) | 0.0001 | 12.75% [11.24%, 14.26%] | 12.75% |
| 1000 | 12.50% [9.76%, 15.24%] | 12.50% | +0.00 pp (0/5) | 0.0001 | 11.50% [9.89%, 13.11%] | 11.50% |

- Short-lived recurrent reverberation existed immediately at offset (`0 ms`:
  69.75% `connections_on` vs 12.88% `connections_off`, 5/5 wirings, 0.513
  spikes/bin), but firing collapsed to near-silence (0.0002 at 50 ms; 0.0001
  at 100+ ms) and accuracy reached exact chance (12.50%) by 100 ms.
- Matched-strength random patterns outperformed photo pulses at 0 ms
  (81.75%) and 50 ms (23.50%) and likewise hit chance by 100 ms.
- This null is specific to this static 256-neuron Izhikevich sheet and does
  not rule out post-offset retention in living biological cultures.

### Round 3a fast diagnostics (*k* = 64 mechanism & *k* = 128 SNR / crowding)

Evaluated across all 10 THINGS-EEG2 subjects (`sub-01`–`sub-10`, 70–200 ms
window, 3 wirings × 1 noise seed = 3 paired runs per recurrence mode, `/30`
across 10 subjects, `record_mode = both`):

- **Why low-rank `site_pulse_transform` survived recurrence at *k* = 64**:
  on `dinov3_vits16` (PR 15.11, top-8 variance 66.1%, lag-1 temporal
  autocorrelation +0.709, no-dish 0.4598), ZCA whitening (`PR = 64.00`,
  top-8 variance 12.6%) collapsed `connections_on` from 0.2945 (64.0% kept)
  to **0.1831** (40.2% kept, −0.1113, 0/30 wins; `connections_off` 0.3387
  vs 0.3939 base). Re-ordering pads (`perm_pad`, seed 3101) jumped
  `connections_on` to **0.3296** (71.7% kept, +0.0352, 30/30 wins;
  `connections_off` 0.4099 / 89.2%), and permuting all 64 slots
  (`perm_all64`, lag-1 *r* +0.045) scored 0.3134 (68.1% kept, +0.0189,
  27/30 wins). On flat `dinov3_convnext_tiny` (`pca_minmax`, PR 55.95,
  no-dish 0.4361), `base` (0.2007 / 46.0% kept), `perm_pad` (0.1866),
  `perm_all64` (0.1870), and `whitened` (0.1948) all stayed low.
- ***k* = 128 choked from both low drive and 16-pad spatial crowding**:
  moving from 8 pads (`PADS_K64`: mean NN distance 0.214, mean NN overlap
  0.507, mean total crosstalk/pad 0.581) to 16 pads (`PADS_K128`: mean NN
  distance 0.179, mean NN overlap 0.618, mean total crosstalk/pad 1.916)
  forced `pulse_amplitude` down from 36.0 to 12.0. Separating amplitude
  from pad crowding on `pca_minmax` (*k* = 128, 10-subject mean EEG *r*):
  - `dinov3_vits16` (no-dish 0.5162): `16×8 @ amp=12` = 0.1451 (28.1% kept;
    off 0.2560) → `16×8 @ amp=36` = 0.2024 (39.1% kept; +0.0573 pure
    amplitude, 30/30 wins; off 0.2497) → `8×16 @ amp=36` = **0.2468**
    (47.8% kept; +0.1017 total vs `16×8 @ 12`, 30/30 wins; +0.0444 pure
    spatial crowding vs `16×8 @ 36`, 29/30 wins; off 0.3951 / 76.5%).
  - `dinov3_convnext_tiny` (no-dish 0.4544): `16×8 @ amp=12` = 0.1329
    (29.2% kept; off 0.2157) → `16×8 @ amp=36` = 0.1597 (35.1% kept;
    +0.0268, 29/30) → `8×16 @ amp=36` = **0.1890** (41.6% kept; +0.0561
    total, 29/30; +0.0293 pure spatial crowding, 29/30; off 0.3248 / 71.4%).
  - Low-drive sanity control (`8×8 @ amp=12`) collapsed firing to
    0.005–0.006 spikes/bin (`connections_on` 0.1397 ViT, 0.0613 ConvNeXt).

### Round 4 (Concentrated pulse packaging, crosstalk-aware pads & uncrowded `8×16`)

Evaluated across all 10 subjects (70–200 ms window, 3 wirings × 1 noise
seed = `/30` paired runs, `PADS_8 = [9, 12, 14, 17, 41, 44, 46, 49]`,
`pulse_amplitude = 36.0`, `record_mode = both`). All PCA, spectrum
exponents, global scalers, and `crosstalk_opt` pad permutations were fit on
training photographs only.

- **Top `connections_on` 10-subject mean EEG *r***:
  `dinov3_vits16_pca_spectrum_8x16_xpad` (`pca_spectrum_dct`, `8×16`,
  *k* = 128, `crosstalk_opt`) reached **0.3122** (59.8% kept from 0.5218
  no-dish; `connections_off` 0.3995 / 76.5%; subject-average `on` 0.4367 /
  66.1%).

| Condition | Encoder | Layout (*k*) | Packaging | Pad order | No-dish *r* | `on` *r* (kept) | `off` *r* (kept) | Δ(on−off) |
| --- | --- | --- | --- | --- | ---: | --- | --- | ---: |
| `dinov3_vits16_site_8x8` | `dinov3_vits16` | `8×8` (64) | `site_pulse_transform` | `default` | 0.4598 | 0.2945 (64.0%) | 0.3939 (85.7%) | −0.0994 |
| `dinov3_vits16_pca_minmax_8x8` | `dinov3_vits16` | `8×8` (64) | `pca_minmax` | `default` | 0.5060 | 0.2560 (50.6%) | 0.3989 (78.8%) | −0.1429 |
| `dinov3_vits16_pca_spectrum_8x8` | `dinov3_vits16` | `8×8` (64) | `pca_spectrum_dct` | `default` | 0.5063 | 0.2899 (57.2%) | 0.3940 (77.8%) | −0.1041 |
| `dinov3_vits16_pca_spectrum_8x8_xpad` | `dinov3_vits16` | `8×8` (64) | `pca_spectrum_dct` | `crosstalk_opt` | 0.5063 | 0.3100 (61.1%) | 0.3990 (78.7%) | −0.0891 |
| `dinov3_vits16_pca_spectrum_stagger_8x8_xpad` | `dinov3_vits16` | `8×8` (64) | `pca_spectrum_stagger` | `crosstalk_opt` | 0.5065 | 0.2212 (43.6%) | 0.3444 (68.0%) | −0.1232 |
| `dinov3_vits16_pca_minmax_8x16` | `dinov3_vits16` | `8×16` (128) | `pca_minmax` | `default` | 0.5162 | 0.2468 (47.8%) | 0.3951 (76.5%) | −0.1483 |
| `dinov3_vits16_site_8x16_xpad` | `dinov3_vits16` | `8×16` (128) | `site_pulse_8x16` | `crosstalk_opt` | 0.4916 | 0.3030 (61.6%) | 0.4056 (82.4%) | −0.1026 |
| `dinov3_vits16_pca_spectrum_8x16_xpad` | `dinov3_vits16` | `8×16` (128) | `pca_spectrum_dct` | `crosstalk_opt` | 0.5218 | **0.3122** (59.8%) | 0.3995 (76.5%) | −0.0873 |
| `dinov3_convnext_tiny_site_8x8` | `dinov3_convnext_tiny` | `8×8` (64) | `site_pulse_transform` | `default` | 0.3524 | 0.2412 (68.4%) | 0.3013 (85.5%) | −0.0601 |
| `dinov3_convnext_tiny_pca_minmax_8x8` | `dinov3_convnext_tiny` | `8×8` (64) | `pca_minmax` | `default` | 0.4361 | 0.2007 (46.0%) | 0.3285 (75.3%) | −0.1278 |
| `dinov3_convnext_tiny_pca_spectrum_8x8_xpad` | `dinov3_convnext_tiny` | `8×8` (64) | `pca_spectrum_dct` | `crosstalk_opt` | 0.4371 | 0.2191 (50.1%) | 0.3178 (72.6%) | −0.0987 |
| `dinov3_convnext_tiny_site_8x16_xpad` | `dinov3_convnext_tiny` | `8×16` (128) | `site_pulse_8x16` | `crosstalk_opt` | 0.3814 | 0.2449 (64.1%) | 0.3049 (79.8%) | −0.0601 |
| `dinov3_convnext_tiny_pca_spectrum_8x16_xpad` | `dinov3_convnext_tiny` | `8×16` (128) | `pca_spectrum_dct` | `crosstalk_opt` | 0.4574 | 0.2169 (47.4%) | 0.3092 (67.5%) | −0.0923 |

- **Spectrum concentration + DCT mixing beat flat `pca_minmax` across both
  architectures and widths**: on ViT, `pca_spectrum_dct + crosstalk_opt`
  gained +0.0540 at `8×8` (29/30 wins, 10/10 subjects) and +0.0655 at
  `8×16` (30/30 wins, 10/10 subjects); on ConvNeXt, it gained +0.0184 at
  `8×8` (25/30) and +0.0279 at `8×16` (29/30). On ViT, `pca_spectrum_dct +
  crosstalk_opt` also beat `site_pulse + crosstalk_opt` (+0.0164 at `8×8`,
  27/30; +0.0092 at `8×16`, 23/30), whereas `site_pulse` still led ConvNeXt
  after the dish (0.2412–0.2449 vs 0.2169–0.2191).
- **Temporal mixing (DCT) was essential**: replacing DCT with 1-PC/slot
  cyclic staggering (`pca_spectrum_stagger`, lag-1 *r* 0.000) dropped ViT
  `8×8` from 0.3100 to 0.2212 (−0.0888, 30/30 wins for DCT; even −0.0348
  below flat `pca_minmax`).
- **Deterministic `crosstalk_opt` pad placement**: placing the top-4
  channels on maximally separated outer corners `[14, 46, 49, 9]` cut top-4
  max Gaussian pad overlap from 0.7298 to 0.0065 (sum 1.1158 → 0.0075),
  lifting ViT `pca_spectrum_dct` by +0.0201 at `8×8` (27/30 wins) and
  +0.0167 at `8×16` (25/30 wins). It did not improve `site_pulse_transform`
  (−0.0009 ViT, −0.0098 ConvNeXt).
- **Uncrowded `8×16` (*k* = 128) recovered *k* = 128** from the 16-pad
  collapse (0.1451 → 0.3122 on ViT), with modest raw gains over `8×8`
  (+0.0023 ViT `pca_spectrum+xpad`, 18/30; +0.0094 ViT `site_pulse+xpad`,
  24/30; +0.0135 ConvNeXt `site_pulse+xpad`, 28/30).

### THINGS-EEG2 10-way category-recognition benchmark

Evaluated on real THINGS-EEG2 training photographs (16,540 photos, 1,654
concepts × 10 photos) across 5 disjoint 10-way panels (7 train / 3 test
photos per concept; chance top-1 = 10.0%; *k* = 64, `PADS_8`,
`pulse_amplitude = 36.0`, 3 wirings × 1 noise seed). All PCA, scalers,
pulse transforms, ridge alpha selection, nearest-centroid fits, and
classifiers were fit strictly on each panel's training photos.

| Condition | Encoder | Packaging | No-dish top-1 | `on` top-1 | `off` top-1 | `on` macro-F1 | `on` retention | `on` NC | `on` silhouette | `off` NC (silhouette) |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `pixel_pca_pca_k64` | `pixel_pca` | `pca_minmax` | 34.7% ± 8.3% | 18.9% ± 7.5% | 27.1% ± 5.9% | 0.156 ± 0.063 | 0.545 | 12.9% ± 5.7% | −0.209 ± 0.029 | 26.2% ± 7.9% (−0.019) |
| `dinov3_vits16_pca_k64` | `dinov3_vits16` | `pca_minmax` | 86.0% ± 5.7% | 40.4% ± 10.8% | 63.3% ± 6.4% | 0.379 ± 0.117 | 0.470 | 11.3% ± 4.8% | −0.185 ± 0.021 | 56.2% ± 4.2% (−0.007) |
| `dinov3_vits16_site_k64` | `dinov3_vits16` | `site_pulse_transform` | 66.7% ± 3.7% | 41.1% ± 9.1% | 65.3% ± 9.5% | 0.393 ± 0.090 | 0.617 | 20.2% ± 9.7% | −0.208 ± 0.028 | 66.0% ± 11.1% (+0.011) |

- A linear/ridge readout from simulated-dish spikes classifies held-out
  photographs of the same THINGS object concept well above 10.0% chance:
  DINOv3 reached **40.4%–41.1%** `connections_on` top-1 (+30.4 to +31.1 pp
  over chance), more than doubling naive `pixel_pca` (18.9%).
- Raw Euclidean clustering in `connections_on` spike space remained poor:
  silhouette scores were negative (−0.185 to −0.209) and nearest-centroid
  accuracy dropped to 11.3%–20.2% (compared with 56.2%–66.0% under
  `connections_off`). Under full recurrence, category separability is
  preserved for a trained linear readout rather than raw Euclidean
  proximity.

### Dish recurrence strength sweep

Holding `dinov3_vits16` + `site_pulse_transform` (`8×8`, *k* = 64,
`pulse_amplitude = 36.0`, `PADS_8`, no-dish 10-subject mean EEG *r* =
0.4598) fixed while scaling recurrent synaptic weights `W`:

| Condition | Recurrent scale | 10-subj mean EEG *r* | Kept fraction | 10-way category top-1 |
| --- | ---: | ---: | ---: | ---: |
| `scale_1.00` | 1.00 | 0.2925 | 63.6% | 41.2% |
| `scale_0.50` | 0.50 | 0.3681 | 80.1% | 50.1% |
| `scale_0.25` | 0.25 | 0.3863 | 84.0% | 56.4% |
| `connections_off` | 0.00 | 0.3910 | 85.0% | 57.7% |

- Both 10-subject EEG carry-through and 10-way category top-1 improved
  monotonically as recurrent synaptic strength decreased from `1.00` →
  `0.50` → `0.25` → `off`. Reducing recurrence to `0.25` recovered nearly
  all of the feedforward signal (84.0% vs 85.0% kept; 56.4% vs 57.7%
  category top-1).

## What the experiments do not support

- The dish has **not** been taught. Synaptic updates with the tested
  surrogate-gradient rules did not produce a reliable held-out gain.
- The dish **carries** a picture; it did not compress one usefully.
  At *k* = 32 the connected dish lost to PCA and to a random projection
  (`compress_summary.json`).
- Far-side carry at 0.156 missed the pre-set 0.173 mark.
- Category accuracy in `vae_repair_score_summary.json` is ordinary
  accuracy. Chance is not zero. Later no-dish **balanced** accuracy, where
  chance is 10%, was DINOv3 0.360, VAE 0.206, pixel PCA 0.211
  (`balanced_and_match.json`).
- **Static recurrence did not improve EEG carry-through or category
  classification.** Across all 10 subjects, `connections_off` beat
  `connections_on` for every encoder in full 64-d (Round 1: −0.0985 DINOv3,
  −0.0578 VAE, −0.0501 pixel PCA), in every Round 3a, 2×2, and Round 4
  condition (−0.0601 to −0.1483), and across the recurrence strength sweep
  (`scale_1.00` 0.2925 / 41.2% → `scale_0.50` 0.3681 / 50.1% → `scale_0.25`
  0.3863 / 56.4% → `connections_off` 0.3910 / 57.7%).
- **Raw Euclidean spike-space clustering is weak under full recurrence.**
  In the 10-way THINGS-EEG2 category benchmark, `connections_on` yielded
  negative silhouette scores (−0.185 to −0.209) and low nearest-centroid
  accuracy (11.3%–20.2%); category separation required a linear ridge
  readout (40.4%–41.1%).
- **No network-level memory at ≥ 100 ms in this static sheet.** Gate 3b
  failed (`round3c_allowed: false`); activity dropped to silence (0.0001
  spikes/bin) and chance (12.50%) by 100 ms, and matched random patterns
  outscored photo pulses at 0–50 ms.
- **The *k* = 64 survival-fraction advantage is pulse packaging, not
  ViT-vs-ConvNeXt architecture.** In the symmetric 2×2 control, low-rank
  `site_pulse_transform` vs `pca_minmax` accounted for +17.7 pp (300/300
  paired seeds) while ViT vs ConvNeXt architecture contributed +0.3 pp.
  Round 1 Gate 1b (*k* = 1 vs *k* = 54/64) was likewise confounded by
  dimensionality, and *k* = 128 on 16 pads (`amp = 12.0`) choked the sheet.
- These are simulation results on one Izhikevich sheet. They are not
  measurements from living neurons, and the Round 3b memory null does not
  rule out retention in real biological cultures.

## How to reproduce a published number

After setup and data download:

```bash
source .venv/bin/activate
python scripts/run_adapter_stage3.py --config configs/adapter.yaml
```

Ten-subject Rounds 1–4, category benchmark, and recurrence study:

```bash
source .venv/bin/activate
python scripts/run_round1_subjects.py --config configs/round1_subjects.yaml
python scripts/run_round2_selection.py --config configs/round2_selection.yaml
python scripts/run_round3a.py --config configs/round3a_carry.yaml
python scripts/run_round3a_2x2.py --config configs/round3a_2x2.yaml
python scripts/run_round3a_diagnostics.py --config configs/round3a_diagnostics.yaml
python scripts/run_round3_memory.py --config configs/round3_memory.yaml
python scripts/run_round4_packaging.py --config configs/round4_packaging.yaml
python scripts/run_category_benchmark.py --config configs/category_benchmark.yaml
python scripts/run_recurrence_study.py --config configs/recurrence_study.yaml
```

Full multi-wiring and ten-subject runs are intended for a Modal A10 (for
example `python scripts/run_modal.py round1`, `phase0_parity`, `round2`,
`round3a`, `round3a_2x2`, `round3a_diagnostics`, `round3_memory`,
`round4_packaging`, `category_benchmark`, or `recurrence_study`). See the
README.
