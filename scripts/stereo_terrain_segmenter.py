#!/usr/bin/env python3
"""Minimal helper module providing `resolve_devices` and `auto_detect_swap` for simple_nav.py.

Created because simple_nav.py imports these two helpers from scripts/stereo_terrain_segmenter.py.
Reuses V4L2 device detection helpers from scripts/stereo_live_ui.py.
"""
from __future__ import annotations

import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from stereo_live_ui import detect_ov9281_devices, parse_device


def resolve_devices(args, calib: dict) -> Tuple[object, object]:
    """Resolve left and right OV9281 capture devices from CLI args, calibration YAML, or V4L2."""
    left_arg = getattr(args, "left_dev", "auto")
    right_arg = getattr(args, "right_dev", "auto")
    if left_arg != "auto" and right_arg != "auto":
        return parse_device(left_arg), parse_device(right_arg)

    cal_l = calib.get("left_device")
    cal_r = calib.get("right_device")
    if cal_l and cal_r and os.path.exists(str(cal_l)) and os.path.exists(str(cal_r)):
        ld = parse_device(left_arg) if left_arg != "auto" else parse_device(cal_l)
        rd = parse_device(right_arg) if right_arg != "auto" else parse_device(cal_r)
        return ld, rd

    ov = detect_ov9281_devices()
    if len(ov) >= 2:
        ld = parse_device(left_arg) if left_arg != "auto" else parse_device(ov[0])
        rd = parse_device(right_arg) if right_arg != "auto" else parse_device(ov[1])
        return ld, rd

    raise SystemExit(
        f"Could not find 2 OV9281 cameras automatically (found {ov}). "
        "Plug both cameras in or pass --left-dev /dev/videoX --right-dev /dev/videoY."
    )


def auto_detect_swap(
    cams,
    half_maps,
    rot: Tuple[bool, bool],
    sgbm,
    _unused=None,
    clahe: Optional[cv2.CLAHE] = None,
    samples: int = 5,
) -> Tuple[bool, int, int]:
    """Check whether swapping left/right cameras yields significantly more valid disparity."""
    m1l, m2l, m1r, m2r = half_maps
    h, w = m1l.shape[:2]

    def score(fa: np.ndarray, fb: np.ndarray, swapped: bool) -> int:
        fl, fr = (fb, fa) if swapped else (fa, fb)
        if rot[0]:
            fl = cv2.rotate(fl, cv2.ROTATE_180)
        if rot[1]:
            fr = cv2.rotate(fr, cv2.ROTATE_180)
        if fl.shape[1] != w or fl.shape[0] != h:
            fl = cv2.resize(fl, (w, h), interpolation=cv2.INTER_AREA)
        if fr.shape[1] != w or fr.shape[0] != h:
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        il = cv2.remap(fl, m1l, m2l, cv2.INTER_LINEAR)
        ir = cv2.remap(fr, m1r, m2r, cv2.INTER_LINEAR)
        if clahe is not None:
            il = clahe.apply(il)
            ir = clahe.apply(ir)
        disp = sgbm.compute(il, ir)
        return int(np.count_nonzero(disp > 16))

    score_norm = 0
    score_swap = 0
    last_seq = None
    got = 0
    t0 = time.monotonic()
    while got < samples and (time.monotonic() - t0) < 4.0:
        fa, _, sa = cams[0].latest()
        fb, _, sb = cams[1].latest()
        if fa is None or fb is None or (sa, sb) == last_seq:
            time.sleep(0.02)
            continue
        last_seq = (sa, sb)
        score_norm += score(fa, fb, False)
        score_swap += score(fa, fb, True)
        got += 1

    if got == 0:
        return False, 0, 0
    should_swap = score_swap > int(1.25 * max(1, score_norm))
    return should_swap, score_norm, score_swap
