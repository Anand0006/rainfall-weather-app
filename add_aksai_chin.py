"""Adds the Aksai Chin polygon from Natural Earth 10m disputed areas
to processed/external_boundaries.geojson. Keeps existing features.

Source: Natural Earth 10m admin-0 disputed areas, version 5.1.0 (public domain).
"""
import json
from pathlib import Path

import shapefile                      # pip install pyshp
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

BASE = Path(__file__).resolve().parent
SHP = BASE / "raw" / "ne_10m_admin_0_disputed_areas.shp"   # change if your file name differs
OUT = BASE / "processed" / "external_boundaries.geojson"

NAME = "Aksai Chin"
LABEL = "Aksai Chin (administered by China, claimed by India)"


def load_aksai_geometry():
    reader = shapefile.Reader(str(SHP))
    fields = [f[0] for f in reader.fields[1:]]          # first field is the deletion flag
    parts = []
    for sr in reader.iterShapeRecords():
        rec = dict(zip(fields, sr.record))
        if str(rec.get("BRK_NAME", "")).strip() == NAME:
            parts.append(shape(sr.shape.__geo_interface__))
    if not parts:
        raise SystemExit(f"No feature with BRK_NAME == '{NAME}' in {SHP}")
    geom = unary_union(parts).buffer(0)
    return geom.simplify(0.003, preserve_topology=True)


def main():
    geom = load_aksai_geometry()

    if OUT.exists():
        data = json.loads(OUT.read_text(encoding="utf-8"))
    else:
        data = {"type": "FeatureCollection", "features": []}

    # Remove an older Aksai Chin feature if the script is run again
    data["features"] = [f for f in data["features"]
                        if f.get("properties", {}).get("name") != NAME]

    data["features"].append({
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {"name": NAME, "label": LABEL},
    })

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    names = [f.get("properties", {}).get("name") or f.get("properties", {}).get("label")
             for f in data["features"]]
    print("Wrote", OUT, "features:", names)


if __name__ == "__main__":
    main()  