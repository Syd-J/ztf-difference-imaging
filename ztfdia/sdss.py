"""SDSS Stripe 82 support (the proposal's complementary dataset).

SDSS 'frame' files are sky-subtracted and calibrated in nanomaggies, with
the flat-field/zero-point vector and a binned sky model stored in extra
HDUs.  We convert each frame into the same layout the ZTF pipeline reads
(flat-fielded counts with the sky added back, plus MAGZP, GAIN, READNOI,
SATURATE, SEEING, PIXSCALE, OBSJD keywords), so every stage runs unchanged.
"""
from __future__ import annotations

import bz2
import io
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage as ndi

SAS = "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301"
SKYSERVER = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
PIXSCALE = 0.396
GAIN = {"g": 3.6, "r": 4.7}          # e-/DN, camcol-3 typical values
DARKVAR = {"g": 1.0, "r": 1.2}       # DN^2


def sql(query: str) -> pd.DataFrame:
    url = SKYSERVER + "?" + urllib.parse.urlencode({"cmd": query, "format": "csv"})
    with urllib.request.urlopen(url, timeout=300) as r:
        txt = r.read().decode()
    return pd.read_csv(io.StringIO(txt), skiprows=1)


def frame_url(run, camcol, field, band):
    return f"{SAS}/{run}/{camcol}/frame-{band}-{run:06d}-{camcol}-{field:04d}.fits.bz2"


def download_frame(run, camcol, field, band, outdir):
    dest = os.path.join(outdir, f"frame-{band}-{run:06d}-{camcol}-{field:04d}.fits")
    if not os.path.exists(dest):
        with urllib.request.urlopen(frame_url(run, camcol, field, band), timeout=300) as r:
            raw = bz2.decompress(r.read())
        with open(dest, "wb") as f:
            f.write(raw)
    return dest


def convert_frame(path, out_img, band, seeing_arcsec, out_unc=None, saturate=40000.0):
    """frame-*.fits (nanomaggies) -> ZTF-like image in flat-fielded counts."""
    with fits.open(path) as hl:
        img = hl[0].data.astype(np.float64)
        hdr = hl[0].header.copy()
        calib = hl[1].data.astype(np.float64)
        sk = hl[2].data
        allsky = sk["ALLSKY"][0].astype(np.float64)
        xi, yi = sk["XINTERP"][0], sk["YINTERP"][0]
    yy, xx = np.meshgrid(yi, xi, indexing="ij")
    sky = ndi.map_coordinates(allsky, [yy, xx], order=1, mode="nearest")    # raw counts
    c0 = float(np.median(calib))
    flat = calib[None, :] / c0
    dn = img / calib[None, :] + sky                       # raw counts incl. sky
    data = (img / c0 + sky * flat).astype(np.float32)     # flat-fielded counts incl. sky
    g = GAIN[band]
    var = (np.clip(dn, 0, None) / g + DARKVAR[band]) * flat ** 2
    h = fits.Header()
    for k in ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2",
              "CD2_1", "CD2_2", "RADESYS", "EQUINOX"):
        if k in hdr:
            h[k] = hdr[k]
    h["MAGZP"] = 22.5 - 2.5 * np.log10(c0)
    h["GAIN"] = g
    h["READNOI"] = float(np.sqrt(DARKVAR[band]) * g)
    h["SATURATE"] = saturate
    h["SEEING"] = float(seeing_arcsec)
    h["PIXSCALE"] = PIXSCALE
    h["MEDFWHM"] = float(seeing_arcsec / PIXSCALE)        # reference FWHM in pixels
    mjd = float(hdr.get("TAI", 0)) / 86400.0
    h["OBSJD"] = mjd + 2400000.5
    h["RUN"] = int(hdr.get("RUN", 0))
    fits.writeto(out_img, data, h, overwrite=True)
    if out_unc:
        fits.writeto(out_unc, np.sqrt(var).astype(np.float32), h, overwrite=True)
    return out_img


def photoobj(pairs, camcol=3):
    """SDSS per-run photometry (truth catalogue) for (run, field) pairs."""
    cond = " or ".join(f"(run={r} and field={f})" for r, f in pairs)
    q = ("select run, field, objID, ra, dec, type, flags, psfMag_r, psfMagErr_r, psfMag_g, "
         "psfMagErr_g, rowv, colv, rowvErr, colvErr from PhotoObjAll "
         f"where camcol={camcol} and ({cond}) and psfMag_r < 23")
    return sql(q)
