# -*- coding: utf-8 -*-
"""Edge headless 截大图 + PIL 按背景色裁剪底部空白"""
import subprocess, sys
from PIL import Image, ImageChops

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BASE = r"d:\SO\stackoverflow_agree_disagree_2years\scripts"
FILES = ["case_votes_q79266971", "case_q79796450", "motivation_longtail",
         "case_zero_q79144840_pass", "case_zero_q79450295"]

for name in FILES:
    url = f"file:///{BASE}/{name}.html".replace("\\", "/")
    raw = f"{BASE}\\_raw_{name}.png"
    out = f"{BASE}\\{name}.png"
    subprocess.run([EDGE, "--headless", "--disable-gpu",
                    f"--screenshot={raw}", "--window-size=1200,9000",
                    "--hide-scrollbars", url],
                   capture_output=True, timeout=60)

    im = Image.open(raw).convert("RGB")
    # 用四角像素的中位数估计背景色
    w, h = im.size
    corners = [im.getpixel((2, 2)), im.getpixel((w - 3, 2)),
               im.getpixel((2, h - 3)), im.getpixel((w - 3, h - 3))]
    bg = tuple(sorted(c[i] for c in corners)[1] for i in range(3))
    bgim = Image.new("RGB", im.size, bg)
    diff = ImageChops.difference(im, bgim).convert("L")
    bbox = diff.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        bottom = min(bbox[3] + 30, h)   # 底部留 30px 余量
        im.crop((0, 0, w, bottom)).save(out)
        print(f"{name}.png  {w}x{bottom}  bg={bg}")
    else:
        im.save(out)
        print(f"{name}.png  (no content bbox, kept full)")
