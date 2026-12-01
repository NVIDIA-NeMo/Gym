#!/usr/bin/env python3
import sys
import xml.etree.ElementTree as ET
import zipfile


ns = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
with zipfile.ZipFile(sys.argv[1]) as z:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    relmap = {x.attrib["Id"]: x.attrib["Target"] for x in rels}
    for sheet in wb.find("m:sheets", ns):
        name = sheet.attrib["name"]
        rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        xml = ET.fromstring(z.read("xl/" + relmap[rid]))
        print("SHEET", name)
        for row in xml.findall(".//m:row", ns):
            vals = []
            for cell in row.findall("m:c", ns):
                inline = cell.find("m:is/m:t", ns)
                v = cell.find("m:v", ns)
                vals.append(inline.text if inline is not None else (v.text if v is not None else ""))
            print("\t".join(vals))
