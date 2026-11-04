# -*- coding: utf-8 -*-
import numpy as np
print("numpy", np.__version__, "newaxis?", hasattr(np, "newaxis"))
print("np.newaxis is", np.newaxis)
import importlib
try:
    m = importlib.import_module("numpy.newaxis")
    print("import submodule ok", m)
except Exception as e:
    print("import_module numpy.newaxis ->", type(e).__name__, e)
print("fallback hasattr:", hasattr(np, "newaxis"))
