"""Builds processed/external_boundaries.geojson: grey, context-only areas.

Sources in raw/:
- gadm41_PAK_2.json: Gilgit-Baltistan (GADM 4.1)
- ne_10m_admin_0_disputed_areas*.shp: Aksai Chin (Natural Earth 5.1.0, public domain)
"""
import json
from pathlib import Path

import shapefile                      # pip install pyshp
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
OUT = BASE / "processed" / "external_boundaries.geojson"
TOL = 0.003
NAME_FIELDS = ("BRK_NAME", "sr_br_name")


def simplify(geom):
    return geom.simplify(TOL, preserve_topology=True)


def gilgit_baltistan():
    with open(RAW / "gadm41_PAK_2.json", encoding="utf-8") as f:
        g = json.load(f)
    parts = [shape(ft["geometry"]).buffer(0) for ft in g["features"]
             if ft["properties"].get("NAME_1") == "Gilgit-Baltistan"]
    if not parts:
        raise SystemExit("No Gilgit-Baltistan features found in gadm41_PAK_2.json")
    return simplify(unary_union(parts))


def aksai_chin():
    for shp in sorted(RAW.glob("ne_10m_admin_0_disputed_areas*.shp")):
        reader = shapefile.Reader(str(shp))
        fields = [f[0] for f in reader.fields[1:]]   # first field is the deletion flag
        parts = []
        for sr in reader.iterShapeRecords():
            rec = dict(zip(fields, sr.record))
            if any(str(rec.get(n, "")).strip("\x00 ") == "Aksai Chin" for n in NAME_FIELDS):
                parts.append(shape(sr.shape.__geo_interface__))
        if parts:
            return simplify(unary_union(parts).buffer(0))
    raise SystemExit("Aksai Chin not found in any ne_10m_admin_0_disputed_areas*.shp in raw/")


def main():
    features = [
        {"type": "Feature", "geometry": mapping(gilgit_baltistan()),
         "properties": {"name": "Gilgit-Baltistan",
                        "label": "Gilgit-Baltistan (administered by Pakistan, claimed by India)"}},
        {"type": "Feature", "geometry": mapping(aksai_chin()),
         "properties": {"name": "Aksai Chin",
                        "label": "Aksai Chin (administered by China, claimed by India)"}},
    ]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                              ensure_ascii=False), encoding="utf-8")
    print("Wrote", OUT, [f["properties"]["name"] for f in features])


if __name__ == "__main__":
    main()