#!/usr/bin/env python3
import csv
import sys
import xml.etree.ElementTree as ET
import zipfile


ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        names = [s.attrib["name"] for s in wb.findall(".//m:sheet", ns)]
        for idx, name in enumerate(names, 1):
            print("SHEET," + name)
            root = ET.fromstring(z.read(f"xl/worksheets/sheet{idx}.xml"))
            for row in root.findall(".//m:row", ns):
                vals = []
                for c in row.findall("m:c", ns):
                    inline = c.find("m:is/m:t", ns)
                    val = inline.text if inline is not None else (c.findtext("m:v", default="", namespaces=ns))
                    vals.append(val or "")
                out = csv.writer(sys.stdout)
                out.writerow(vals)
