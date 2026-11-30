"""Public manifest of the pre-study corpus (merged_v5), which itself is not released.

Run from the repo root on the machine that has the corpus:
    python make_corpus_manifest.py "C:/Users/<user>/Desktop/train_model/merged_v5"

Writes (both safe to commit; no images or labels are copied):
    results/corpus_manifest.csv           one row per file: path, split, kind, SHA-256, size, boxes per class (labels)
    results/corpus_manifest_summary.json  image and box counts per split and class, and one SHA-256 over the whole manifest
"""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

# the 11 product classes in model order (same list as dlcore/common.py); a data.yaml in the corpus folder takes precedence
PRODUCT = ["algal_spot", "leaf_spot_blight", "leafhopper_damage", "pink_disease", "psyllid", "psyllid_damage",
           "root_disease", "scale_insect", "stem_borer", "web_blight", "weevil_damage"]


def class_names(root):
    for y in sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml")):
        try:
            import yaml
            names = yaml.safe_load(y.read_text(encoding="utf-8")).get("names")
        except Exception:
            continue
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            print(f"class names from {y.name}: {names}")
            return list(names)
    print("no data.yaml with names found; using the product class list")
    return PRODUCT

IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_of(rel):
    parts = [x.lower() for x in rel.parts]
    for s in ("train", "val", "test", "bg_test"):
        if s in parts:
            return s
    return "other"


def main(root):
    root = Path(root)
    if not root.is_dir():
        sys.exit(f"not a folder: {root}")
    names = class_names(root)
    rows, img_n, box_n = [], Counter(), defaultdict(Counter)
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = p.relative_to(root)
        in_labels = any(x.lower() == "labels" for x in rel.parts)
        kind = "image" if p.suffix.lower() in IMG else "label" if (p.suffix.lower() == ".txt" and in_labels) else "other"
        split = split_of(rel)
        counts = Counter()
        if kind == "label":
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    c = int(float(line.split()[0]))
                except (ValueError, IndexError):
                    continue                      # blank or non-YOLO line
                counts[names[c] if c < len(names) else f"class_{c}"] += 1
            box_n[split].update(counts)
        elif kind == "image":
            img_n[split] += 1
        rows.append({"path": rel.as_posix(), "split": split, "kind": kind, "sha256": sha256(p),
                     "bytes": p.stat().st_size, "boxes": json.dumps(dict(sorted(counts.items()))) if kind == "label" else ""})
    out = Path("results") / "corpus_manifest.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "corpus": "merged_v5 (pre-study corpus; not released)",
        "files": len(rows),
        "images_per_split": dict(img_n),
        "boxes_per_split_and_class": {s: dict(sorted(c.items())) for s, c in box_n.items()},
        "boxes_total": sum(sum(c.values()) for c in box_n.values()),
        "class_names": names,
        "manifest_sha256": sha256(out),
        "sources": "Mostly the author's own photographs from Malaysian orchards; a small share sent by growers for "
                   "diagnosis; and images from two public Vietnamese datasets (Nguyen Thanh et al. 2025, "
                   "doi:10.17632/pxzvksbwnj.4; Nguyen 2025, doi:10.17632/mhjwyb5p48.1), relabelled with boxes.",
    }
    (Path("results") / "corpus_manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("files", "images_per_split", "boxes_total")}, indent=2))
    print("wrote results/corpus_manifest.csv and results/corpus_manifest_summary.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
