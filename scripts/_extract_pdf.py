#!/usr/bin/env python3
"""Extract text from PDF for reading."""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "pymupdf", "-q"])
import fitz
doc = fitz.open(r"d:\QQ文档\Lei2025_HyDE_Retrieval.pdf")
print(f"Total pages: {len(doc)}")
for i in range(min(12, len(doc))):
    text = doc[i].get_text()
    print(f"\n=== PAGE {i+1} ===")
    print(text[:2500])
