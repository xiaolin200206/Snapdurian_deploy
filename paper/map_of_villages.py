"""Makes the two tables behind the map of Fig. 2A: the number of villages in each half-degree cell, and the outline of Africa.
    python paper/map_of_villages.py --villages <table with lat, lon and year of the PovertyMap villages> --countries <Natural Earth countries, 1:110 million, .shp>
Writes paper/results/villages_by_cell.csv and paper/results/africa_outline.csv. No position of a village is written. Needs geopandas."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT, CELL = ROOT / "paper" / "results", 0.5


def cells(table):
    spec = importlib.util.spec_from_file_location("poverty_places", ROOT / "poverty/code/poverty_places.py")
    design = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(design)
    v, t = pd.read_csv(ROOT / "poverty/design_poverty/villages.csv"), pd.read_csv(table)[["lat", "lon", "year"]]
    t = t.assign(key=design.match(t, set(v.key))).merge(v, on="key")
    t["lon_cell"], t["lat_cell"] = np.floor(t.lon / CELL) * CELL, np.floor(t.lat / CELL) * CELL
    return t.groupby(["country", "lon_cell", "lat_cell"]).size().rename("villages").reset_index()


def outline(shapes):
    import geopandas
    from shapely.ops import unary_union
    a = geopandas.read_file(shapes)
    a = a[a["continent" if "continent" in a else "CONTINENT"] == "Africa"]
    rows, parts = [], sorted(unary_union(a.geometry.buffer(0.01)).geoms, key=lambda p: -p.area)
    for n, p in enumerate(p for p in parts if p.area >= 0.5):
        rows += [(n, round(x, 2), round(y, 2)) for x, y in p.simplify(0.05).exterior.coords]
    return pd.DataFrame(rows, columns=["part", "lon", "lat"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--villages")
    a.add_argument("--countries")
    a = a.parse_args()
    if a.villages:
        cells(a.villages).to_csv(OUT / "villages_by_cell.csv", index=False)
    if a.countries:
        outline(a.countries).to_csv(OUT / "africa_outline.csv", index=False)
