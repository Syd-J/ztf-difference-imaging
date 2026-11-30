# ztf-difference-imaging

A from-first-principles difference imaging pipeline for detecting and localizing transients in Zwicky Transient Facility (ZTF) survey images, validated on SDSS Stripe 82: registration, Alard–Lupton PSF matching, matched-filter detection and real–bogus classification.

Course project (Digital Image Processing): detection, localisation and coarse
categorisation of transient sources in Zwicky Transient Facility (ZTF) images.
Team: Akshit (2024101121), Siddhi (2025701056), Siddharth (2025701046) — equal contributions.

Every stage that constitutes difference imaging is implemented in this
repository. Astropy is used only for FITS I/O and WCS transforms; NumPy/SciPy
only for arrays, FFTs, linear algebra and elementary filters. SEP (SExtractor)
and ZTF's own production difference images are used **only** as external
baselines.

## Pipeline

| Stage | Module | Technique |
|---|---|---|
| 1. Preprocessing | `ztfdia/preprocess.py` | bit-mask + saturation masks grown by dilation; L.A.Cosmic (Laplacian edge detection); CCD noise model |
| 2. Background | `ztfdia/background.py` | mesh of sigma-clipped mode estimates, median-filtered, bicubic-spline interpolated |
| 3. Detection | `ztfdia/detect.py` | PSF-matched filtering, thresholding, run-length union-find connected components, watershed deblending, windowed centroids |
| PSF | `ztfdia/psf.py` | empirical PSF by Fourier-shifted median stacking; pixel-integrated Gaussian FWHM |
| 4. Registration | `ztfdia/register.py` | phase correlation over the 8 dihedral orientations, mutual-NN matching, polynomial LSQ with clipping, nearest/bilinear/bicubic/Lanczos-3 resampling with mask & variance propagation |
| 5. PSF matching | `ztfdia/psfmatch.py` | Alard–Lupton Gaussian×polynomial basis (separable), Bramich delta basis, spatially varying kernel, normal equations over stamps with χ² clipping, kernel sum fixed to large-aperture flux ratio |
| 5b. ZOGY | `ztfdia/zogy.py` | proper image subtraction in the Fourier domain (comparison) |
| 6. Detection in D | `ztfdia/subtract.py` | matched filter (FFT), empirical noise renormalisation, peak finding, sub-pixel PSF photometry, WCS localisation |
| 7. Real–bogus | `ztfdia/realbogus.py` | 14 engineered features; logistic regression (IRLS) and gradient-boosted trees in NumPy; CNN comparison in `scripts/train_realbogus.py` |
| 7b. Categories | `ztfdia/categorize.py` | sign, morphology, reference context, same-night motion |
| 8. Evaluation | `ztfdia/inject.py`, `ztfdia/evaluate.py` | synthetic injection + logistic efficiency fit; alert cross-match, precision/recall, astrometry |
| SDSS adapter | `ztfdia/sdss.py` | frame conversion (nanomaggies → flat-fielded counts + sky), SkyServer truth catalogue |
| Orchestration | `ztfdia/pipeline.py` | `Config`, `prepare_reference`, `prepare_science`, `run_epoch` |

## Install

```bash
git clone https://github.com/Syd-J/ztf-difference-imaging
cd ztf-difference-imaging
pip install -r requirements.txt        # torch, sep, photutils, astroalign are optional
```

The final report (PDF and LaTeX source) is in `report/`.

## Reproduce

```bash
# 1. data (≈0.1 GB per epoch; retries on IRSA errors). Targets/epochs: scripts/targets.py
python scripts/fetch_data.py --out data

# 2. all epochs: subtraction, candidates, features, alert cross-match,
#    4 injection rounds x 300 sources, ZTF-production baseline, forced photometry
python scripts/run_survey.py --data data --target m101 --rounds 4 --n-inject 300

# 3. controlled experiments (interpolation, basis, normalisation, direction, ZOGY, naive)
python scripts/run_experiments.py --data data --epoch 20250618326181

# 4. real-bogus classifiers (logistic, boosted trees, CNN), then the catalogue
python scripts/train_realbogus.py --target m101
python scripts/make_catalog.py --data data --target m101

# 5. SDSS Stripe 82: 11 epochs vs a reference run, catalogue truth, motion, light curves
python scripts/run_stripe82.py --data data/s82

# 6. external baselines and figures
python scripts/compare_sep.py data/m101/<...>_sciimg.fits data/m101/<...>_mskimg.fits
python scripts/compare_baselines.py data/m101        # astroalign + photutils
python scripts/make_figures.py --data data --target m101 --heavy

# unit tests
pytest -q tests
```

Run times on one CPU core: about 75 s per epoch for the full chain on a
3200×3200 frame (preprocessing 19 s, registration + Lanczos resampling 23 s,
kernel fit + convolution 20 s, matched-filter detection 4 s).

## Outputs

* `results/m101/transient_candidates.csv` and `results/s82/transient_candidates.csv` —
  candidate catalogues (RA/Dec, epoch, PSF magnitude, S/N, real–bogus score,
  category, matched truth).
* `results/s82/lightcurves.csv` — forced-photometry light curves of recurring sources.
* `results/m101/*_summary.json` — per-epoch diagnostics and metrics.
* `results/experiments/*` — controlled-experiment metrics.
* `figures/` — all report figures; `report/` — LaTeX source of the report.

## Minimal API

```python
from ztfdia.pipeline import Config, prepare_reference, run_epoch
cfg = Config()                                   # Lanczos-3, AL basis, aperture-normalised kernel
ref = prepare_reference("..._refimg.fits", "..._refunc.fits", cfg)
res = run_epoch("..._sciimg.fits", "..._mskimg.fits", ref, cfg)
res.cands[["ra", "dec", "mag", "snr", "sign"]]   # candidates
res.D, res.snr                                    # difference image, matched-filter S/N map
```

## Notes

* The ZTF reference is mirrored in x relative to the science frame; registration
  searches all 8 orientations, so no WCS prior is needed.
* The kernel sum is fixed to the large-aperture star flux ratio: the two PSFs
  have different wings, and a free fit (dominated by PSF cores) over-subtracts
  extended galaxies by ~5%.
* During the final week of the project the IRSA image service returned HTTP 500
  for every request, so the ZTF results use one epoch; the scripts loop over all
  epochs in `scripts/targets.py` and need no changes once IRSA is up. The
  multi-epoch results come from SDSS Stripe 82.
