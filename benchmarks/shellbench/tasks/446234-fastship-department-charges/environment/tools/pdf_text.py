#!/usr/bin/env python3
import re
import sys
import zlib
from pathlib import Path


def unescape(s):
    return s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")


for name in sys.argv[1:]:
    data = Path(name).read_bytes()
    texts = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        chunk = m.group(1)
        try:
            chunk = zlib.decompress(chunk)
        except Exception:
            pass
        for t in re.findall(rb"\((?:\\.|[^\\)])*\)\s*Tj", chunk):
            texts.append(unescape(t[1:-4].decode("latin-1", "replace")))
    print("\n".join(texts))
