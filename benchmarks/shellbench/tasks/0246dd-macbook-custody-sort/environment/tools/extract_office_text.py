#!/usr/bin/env python3
import re
import sys
import zipfile


for p in sys.argv[1:]:
    try:
        with zipfile.ZipFile(p) as z:
            data = z.read("word/document.xml").decode("utf-8", "replace")
        print(p)
        print(re.sub("<[^>]+>", " ", data))
    except Exception as e:
        print(f"{p}: {e}")
