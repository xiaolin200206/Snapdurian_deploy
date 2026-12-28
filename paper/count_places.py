"""Counts the images (and image sequences) of two public collections by place, for fig. S8. It needs only the metadata files of the releases, no image:
    python paper/count_places.py --iwildcam <iwildcam_v2.0/metadata.csv> --fmow <fmow_v1.1/rgb_metadata.csv>
Writes paper/results/camera_images_by_place.csv (camera traps, by class, location and split) and paper/results/fmow_images_by_country.csv."""
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--iwildcam", required=True)
    a.add_argument("--fmow", required=True)
    a = a.parse_args()
    t = pd.read_csv(a.iwildcam, usecols=["y", "split", "location_remapped", "sequence_remapped"], low_memory=False)
    t = t.rename(columns={"y": "class", "location_remapped": "location", "sequence_remapped": "sequence"})
    t["split"] = t.split.eq("train").map({True: "training", False: "other"})
    t.groupby(["class", "location", "split"]).sequence.agg(images="size", sequences="nunique").reset_index().to_csv(OUT / "camera_images_by_place.csv", index=False)
    f = pd.read_csv(a.fmow, usecols=["split", "country_code"], low_memory=False)
    f[f.split != "seq"].country_code.value_counts().rename_axis("place").rename("images").reset_index().to_csv(OUT / "fmow_images_by_country.csv", index=False)
