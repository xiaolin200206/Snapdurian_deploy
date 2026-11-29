"""List the GPS position of every study photograph, per farm and per tree.

Run from the repo root on the computer that has data/:   python list_gps.py

Sources, in this order for each photo:
  1. lat / lon recorded by the app in the export's photos.csv (copied into data/sites/<site>/renamed/photos.csv);
  2. GPS in the photo's own EXIF, if the app column is empty.
Photos that the rename step could not assign to a tree (data/sites/<site>/unassigned/) are included too.

Writes, all inside data/gps/ (data/ is git-ignored; these are growers' locations, keep them private):
  photos_gps.csv   one row per photo: site, tree, file, time, lat, lon, source
  trees_gps.csv    one row per tree: photo count and centre
  sites_gps.csv    one row per farm: photo count, how many have a position, centre, spread
  map.html         all positions on a map (open in a browser; needs internet for the map tiles)
"""
import csv, json, math, re, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITES = ROOT / "data" / "sites"
OUT = ROOT / "data" / "gps"
IMG_EXT = {".jpg", ".jpeg", ".png", ".heic"}


def exif_gps(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            g = im.getexif().get_ifd(0x8825)
        if not g or 2 not in g or 4 not in g:
            return None

        def deg(v):
            d, m, s = (float(x) for x in v)
            return d + m / 60 + s / 3600
        lat, lon = deg(g[2]), deg(g[4])
        if g.get(1, "N") in ("S", b"S"):
            lat = -lat
        if g.get(3, "E") in ("W", b"W"):
            lon = -lon
        return lat, lon
    except Exception:
        return None


def num(x):
    try:
        v = float(str(x).strip())
        return v if math.isfinite(v) and v != 0 else None
    except ValueError:
        return None


def metres(a, b):
    """Distance in metres between two (lat, lon) points."""
    r = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def tree_of(name):
    m = re.search(r"t(\d+)_", name)
    return int(m.group(1)) if m else None


def site_rows(site_dir):
    site = site_dir.name
    rows, seen = [], set()
    pcsv = site_dir / "renamed" / "photos.csv"
    img_dir = site_dir / "renamed" / "images"
    if pcsv.exists():
        for r in csv.DictReader(open(pcsv, encoding="utf-8-sig")):
            lat, lon = num(r.get("lat")), num(r.get("lon"))
            src = "app"
            if lat is None or lon is None:
                g = exif_gps(img_dir / r["file"])
                lat, lon, src = (g[0], g[1], "exif") if g else (None, None, "none")
            rows.append({"site": site, "tree": r.get("tree", ""), "file": r["file"],
                         "taken_at": r.get("taken_at_myt", ""), "lat": lat, "lon": lon, "source": src})
            seen.add(r["file"])
    # images without a photos.csv row, and photos never assigned to a tree
    for folder, label in ((img_dir, ""), (site_dir / "unassigned", "unassigned")):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXT or p.name in seen:
                continue
            g = exif_gps(p)
            rows.append({"site": site, "tree": label or (tree_of(p.name) or ""), "file": p.name, "taken_at": "",
                         "lat": g[0] if g else None, "lon": g[1] if g else None, "source": "exif" if g else "none"})
    return rows


def centre(pts):
    return statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts)


def main():
    if not SITES.exists():
        raise SystemExit(f"no {SITES}: run this from the repo root on the computer that has data/")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in SITES.iterdir() if p.is_dir()):
        rows += site_rows(d)
    if not rows:
        raise SystemExit("no photos found under data/sites/*/renamed or unassigned")

    with open(OUT / "photos_gps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    trees, sites = {}, {}
    for r in rows:
        sites.setdefault(r["site"], []).append(r)
        trees.setdefault((r["site"], str(r["tree"])), []).append(r)

    with open(OUT / "trees_gps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["site", "tree", "photos", "with_position", "lat", "lon"])
        for (s, t), rs in sorted(trees.items(), key=lambda kv: (kv[0][0], int(kv[0][1]) if kv[0][1].isdigit() else 999)):
            pts = [(r["lat"], r["lon"]) for r in rs if r["lat"] is not None]
            c = centre(pts) if pts else ("", "")
            w.writerow([s, t, len(rs), len(pts), *c])

    print(f"{'farm':<10}{'photos':>8}{'app':>6}{'exif':>6}{'none':>6}   centre (median)            spread")
    summary = []
    for s, rs in sites.items():
        pts = [(r["lat"], r["lon"]) for r in rs if r["lat"] is not None]
        n = {k: sum(r["source"] == k for r in rs) for k in ("app", "exif", "none")}
        if pts:
            c = centre(pts)
            d = sorted(metres(c, p) for p in pts)
            p95 = d[min(len(d) - 1, int(0.95 * len(d)))]
            spread = f"95% within {p95:,.0f} m, max {d[-1]:,.0f} m"
        else:
            c, spread = ("", ""), "no positions"
        summary.append([s, len(rs), n["app"], n["exif"], n["none"], *c, spread])
        cs = f"{c[0]:.5f}, {c[1]:.5f}" if pts else "-"
        print(f"{s:<10}{len(rs):>8}{n['app']:>6}{n['exif']:>6}{n['none']:>6}   {cs:<26} {spread}")
    with open(OUT / "sites_gps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["site", "photos", "from_app", "from_exif", "no_position", "lat", "lon", "spread"])
        w.writerows(summary)

    pts = [r for r in rows if r["lat"] is not None]
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
    colour = {s: palette[i % len(palette)] for i, s in enumerate(sites)}
    data = [{"s": r["site"], "t": str(r["tree"]), "f": r["file"], "a": r["lat"], "o": r["lon"]} for r in pts]
    html = """<!doctype html><meta charset="utf-8"><title>Study photo positions (private)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{height:100%;margin:0}#k{position:absolute;z-index:999;top:10px;right:10px;background:#fff;padding:6px 10px;font:13px sans-serif;border-radius:4px}</style>
<div id="m"></div><div id="k"></div><script>
const D=__DATA__, C=__COLOUR__;
const m=L.map('m'); L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:20,attribution:'&copy; OpenStreetMap'}).addTo(m);
const b=[]; D.forEach(p=>{L.circleMarker([p.a,p.o],{radius:4,color:C[p.s],weight:1,fillOpacity:.8}).bindPopup(p.s+' tree '+p.t+'<br>'+p.f).addTo(m); b.push([p.a,p.o]);});
if(b.length) m.fitBounds(b,{padding:[20,20]});
document.getElementById('k').innerHTML=Object.entries(C).map(([s,c])=>'<span style="color:'+c+'">&#9679;</span> '+s).join('<br>');
</script>"""
    (OUT / "map.html").write_text(html.replace("__DATA__", json.dumps(data)).replace("__COLOUR__", json.dumps(colour)), encoding="utf-8")
    print(f"\n{len(rows)} photos, {len(pts)} with a position.  Files in {OUT}: photos_gps.csv, trees_gps.csv, sites_gps.csv, map.html")
    print("These are growers' locations: keep data/gps/ private (data/ is git-ignored).")


if __name__ == "__main__":
    main()
