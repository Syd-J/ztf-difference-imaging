"""Fields and exposures analysed (all public ZTF data, r band)."""
TARGETS = {
    # M101 / SN 2023ixf: high Galactic latitude, a bright extended host galaxy.
    # 2025-06-24 has two exposures ~1 h apart (same-night pair for motion tests);
    # 2026-01-14 has worse seeing than the reference (exercises convolving the reference).
    "m101": dict(field=792, ccd=7, qid=2, filter="zr", sn=("SN 2023ixf", 210.910750, 54.311694),
                 epochs=[20250613298785, 20250616309931, 20250618326181, 20250622284502,
                         20250624322326, 20250624363125, 20251211515023, 20251218549306,
                         20251221533681, 20260114407569]),
}
