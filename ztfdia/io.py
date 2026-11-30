"""Archive access and FITS / alert ingestion.

Astropy is used for FITS reading and WCS transforms; plain HTTPS is used
for the IRSA Image Browse Engine (IBE) because it exposes stable URL
patterns for every ZTF data product.
"""
from __future__ import annotations

import io as _io
import os
import tarfile
import time
import urllib.request
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.simplefilter("ignore", FITSFixedWarning)

IBE = "https://irsa.ipac.caltech.edu/ibe"


# --------------------------------------------------------------------- archive
def query_science_epochs(ra: float, dec: float) -> pd.DataFrame:
    """All ZTF science exposures (quadrant level) covering (ra, dec)."""
    url = f"{IBE}/search/ztf/products/sci?POS={ra},{dec}&ct=csv"
    last = None
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                txt = r.read().decode()
            if txt.startswith("in_row_id") or "obsdate" in txt.split("\n", 1)[0]:
                break
            last = txt[:80]
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(3 + 3 * k)
    else:
        raise RuntimeError(f"IRSA query failed: {last}")
    df = pd.read_csv(_io.StringIO(txt))
    df["date"] = pd.to_datetime(df["obsdate"], format="mixed")
    return df


def sci_url(filefracday, field, filtercode, ccdid, qid, suffix) -> str:
    ffd = str(filefracday)
    y, md, frac = ffd[:4], ffd[4:8], ffd[8:]
    base = f"ztf_{ffd}_{int(field):06d}_{filtercode}_c{int(ccdid):02d}_o_q{int(qid)}"
    return f"{IBE}/data/ztf/products/sci/{y}/{md}/{frac}/{base}_{suffix}"


def ref_url(field, filtercode, ccdid, qid, suffix) -> str:
    f = f"{int(field):06d}"
    base = f"ztf_{f}_{filtercode}_c{int(ccdid):02d}_q{int(qid)}"
    return (f"{IBE}/data/ztf/products/ref/{f[:3]}/field{f}/{filtercode}/"
            f"ccd{int(ccdid):02d}/q{int(qid)}/{base}_{suffix}")


def download(url: str, dest: str, retries: int = 6, min_bytes: int = 1000) -> str:
    """Download with retries (IRSA occasionally answers 503 with a tiny HTML page)."""
    if os.path.exists(dest) and os.path.getsize(dest) > min_bytes:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, open(dest, "wb") as f:
                f.write(r.read())
            if os.path.getsize(dest) > min_bytes:
                return dest
            last = "response too small (probably an error page)"
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"download failed: {url} ({last})")


SCI_PRODUCTS = ("sciimg.fits", "mskimg.fits", "alerts_ztf.tar.gz",
                "scimrefdiffimg.fits.fz", "diffimgpsf.fits")
REF_PRODUCTS = ("refimg.fits", "refunc.fits")


def fetch_epoch(row, outdir: str, products=SCI_PRODUCTS) -> dict:
    out = {}
    for p in products:
        url = sci_url(row["filefracday"], row["field"], row["filtercode"],
                      row["ccdid"], row["qid"], p)
        dest = os.path.join(outdir, os.path.basename(url))
        try:
            out[p] = download(url, dest, min_bytes=100 if "alerts" in p else 1000)
        except RuntimeError as e:
            print("  warning:", e)
    return out


def fetch_reference(field, filtercode, ccdid, qid, outdir, products=REF_PRODUCTS):
    out = {}
    for p in products:
        url = ref_url(field, filtercode, ccdid, qid, p)
        out[p] = download(url, os.path.join(outdir, os.path.basename(url)))
    return out


# ----------------------------------------------------------------------- images
@dataclass
class Frame:
    """A calibrated image with its metadata (pixel values in DN)."""
    data: np.ndarray
    header: fits.Header
    wcs: WCS
    mask: np.ndarray | None = None          # True = bad
    var: np.ndarray | None = None           # per-pixel variance (DN^2)
    bkg: np.ndarray | None = None
    bkg_rms: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    @property
    def zp(self) -> float:
        return float(self.header.get("MAGZP"))

    @property
    def gain(self) -> float:
        return float(self.header.get("GAIN", 6.2))

    @property
    def saturate(self) -> float:
        return float(self.header.get("SATURATE", 5e4))


def load_frame(path: str, hdu: int | None = None) -> Frame:
    with fits.open(path, memmap=False) as hl:
        if hdu is None:
            hdu = 1 if (len(hl) > 1 and hl[0].data is None) else 0
        data = np.asarray(hl[hdu].data, dtype=np.float32)
        hdr = hl[hdu].header.copy()
    return Frame(data=data, header=hdr, wcs=WCS(hdr))


# ZTF science-mask bits considered "bad": everything except bits 1 and 11,
# which only flag that a source was detected there.  6141 is IPAC's
# recommended BADBITS value (aircraft/satellite, low/high responsivity,
# noisy, ghost, bleed, spike, saturated, dead, NaN, halo).
ZTF_BADBITS = 6141


def load_ztf_mask(path: str) -> np.ndarray:
    m = fits.getdata(path).astype(np.int32)
    return (m & ZTF_BADBITS) != 0


# ----------------------------------------------------------------------- alerts
ALERT_FIELDS = ["candid", "pid", "jd", "ra", "dec", "xpos", "ypos", "magpsf",
                "sigmapsf", "isdiffpos", "rb", "drb", "scorr", "ssdistnr",
                "ssnamenr", "distpsnr1", "sgscore1", "srmag1", "distnr",
                "magnr", "fwhm", "elong", "nneg", "nbad", "diffmaglim"]


def read_alerts(tar_path: str) -> pd.DataFrame:
    """Parse a ZTF per-exposure alert tarball (Avro packets) into a table."""
    import fastavro
    rows = []
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if not m.name.endswith(".avro"):
                continue
            for rec in fastavro.reader(_io.BytesIO(t.extractfile(m).read())):
                c = rec["candidate"]
                r = {k: c.get(k) for k in ALERT_FIELDS}
                r["objectId"] = rec["objectId"]
                rows.append(r)
    df = pd.DataFrame(rows, columns=["objectId"] + ALERT_FIELDS)
    if len(df):
        df["isdiffpos"] = df["isdiffpos"].isin(["t", "1", True, 1])
    return df
