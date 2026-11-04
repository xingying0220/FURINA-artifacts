#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Crop bottom (and right) white margin from PNG(s). Usage: python crop_white.py a.png b.png ..."""
import sys
from PIL import Image
import numpy as np

for p in sys.argv[1:]:
    im = Image.open(p)
    a = np.array(im.convert("L"))
    rows = np.where((a < 250).any(axis=1))[0]
    cols = np.where((a < 250).any(axis=0))[0]
    h = int(rows.max()) + 40 if len(rows) else a.shape[0]
    w = int(cols.max()) + 40 if len(cols) else a.shape[1]
    box = (0, 0, min(w, a.shape[1]), min(h, a.shape[0]))
    im.crop(box).save(p)
    print(p, f"{a.shape[1]}x{a.shape[0]} -> {box[2]}x{box[3]}")
