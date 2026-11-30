"""ztfdia: a from-first-principles difference imaging pipeline for ZTF data.

Stages (see README):
  io          -> archive access (IRSA IBE), FITS ingestion, alert packets
  preprocess  -> bad-pixel / saturation masks, L.A.Cosmic cosmic-ray rejection
  background  -> mesh-of-medians sky estimation
  detect      -> thresholding, connected components, watershed deblending, centroids
  psf         -> empirical PSF construction from isolated stars
  register    -> phase correlation, star matching, transform fitting, resampling
  psfmatch    -> Alard-Lupton kernel fitting (linear least squares)
  zogy        -> Zackay-Ofek-Gal-Yam proper image subtraction (comparison)
  subtract    -> difference image, matched-filter detection, localization
  realbogus   -> feature extraction + classifiers (logistic, boosted trees)
  categorize  -> coarse image-domain categorization
  inject      -> synthetic source injection
  evaluate    -> completeness fitting, alert cross-match, astrometry
"""
__version__ = "1.0.0"
