import json
from pathlib import Path
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
PROC = BASE / "processed"
OUT = PROC / "external_boundaries.geojson"

with open(RAW / "gadm41_PAK_2.json", encoding="utf-8") as f:
    g = json.load(f)

parts = [shape(ft["geometry"]) for ft in g["features"]
         if "gilgit" in ft["properties"]["NAME_1"].lower()]
gb = unary_union(parts).simplify(0.02, preserve_topology=True)

feature = {
    "type": "Feature",
    "geometry": mapping(gb),
    "properties": {
        "label": "Gilgit-Baltistan (administered by Pakistan, claimed by India)",
        "category": "externally administered",
    },
}
OUT.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}), encoding="utf-8")
print("Saved", OUT, "| source parts:", len(parts))