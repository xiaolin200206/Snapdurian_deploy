"""Exploratory analyses for the paper (not pre-registered). Run from the repo root on the computer that has data/.

    python paper_analyses.py all-class        # appendix: mAP50 over all classes present (from results/*/scores.json, no inference)
    python paper_analyses.py per-tree         # per-tree H1/H3 differences, exact sign-flip tests, leave-one-tree-out
    python paper_analyses.py ul-preproc       # D12: H1 with Ultralytics pre-processing instead of the server's
    python paper_analyses.py all              # all three

Writes results/exploratory/<name>.md and .json (tree numbers and scores only, no images or positions).

per-tree reuses the prediction caches that `dl.py score` wrote (data/sites/<site>/preds/<model>_<sha12>_e2.npz).
If a cache is missing it looks for the ONNX file by the 8-character hash in its name under models/, runs*, data/ and
freeze*/, checks the full SHA-256 against scores.json, and runs it once (the cache is then written as dl.py would).
ul-preproc runs v0-v3 from models/ on the locked test sets (about 220 images per model; a few minutes on a CPU).
"""
import itertools, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import dl
from dlcore.common import CORE, IDX, PRODUCT, images_in, read_yolo, xywhn_to_xyxy_px
from dlcore.infer import Detector, MAX_NMS, MAX_WH, nms
from dlcore.metrics import ap_per_class, match_tp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "exploratory"
H1_SITES = [("penang", "v0", "v1"), ("johor", "v1", "v2"), ("labis", "v2", "v3")]
H3 = {"penang": (["S1_s0", "S1_s1", "S1_s2"], ["v0", "R0_s1", "R0_s2"]),
      "johor": (["S2_s0", "S2_s1", "S2_s2"], ["v1", "R1_s1", "R1_s2"]),
      "labis": (["S3_s0", "S3_s1", "S3_s2"], ["v2", "R2_s1", "R2_s2"])}
ALL_SITES = ["pahang", "penang", "johor", "labis"]
B = 2000


def scores(site):
    return json.loads((ROOT / "results" / site / "scores.json").read_text(encoding="utf-8"))


def write(name, md, js):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text(md, encoding="utf-8")
    (OUT / f"{name}.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    print(f"written: {OUT / (name + '.md')}")


# ------------------------------------------------------------------ appendix: all classes
def all_class():
    lines = ["# mAP50 over all classes present on each farm's test trees (exploratory)", "",
             "Same predictions and evaluator as the main results; the mean runs over every class with at least one",
             "ground-truth box on the farm's test trees (scale_insect scored as psyllid), not only the core classes.", ""]
    js = {}
    for s in ALL_SITES:
        d = scores(s)
        gt = d["gt_boxes_merged"]
        lines += [f"## {s.capitalize()}", "",
                  "Classes present (boxes): " + ", ".join(f"{k} ({v})" for k, v in gt.items()),
                  f"Core classes: {', '.join(d['core_classes_used'])}", "",
                  "| model | mAP50-core | mAP50-all |", "|---|---|---|"]
        js[s] = {}
        for m, v in d["models"].items():
            lines.append(f"| {m} | {v['mAP50_core']:.3f} | {v['mAP50_all']:.3f} |")
            js[s][m] = {"mAP50_core": v["mAP50_core"], "mAP50_all": v["mAP50_all"]}
        lines.append("")
    lines += ["## H1 with all classes", "", "| farm | older | newer | diff (core) | diff (all classes) |", "|---|---|---|---|---|"]
    diffs = []
    for s, old, new in H1_SITES:
        m = scores(s)["models"]
        dc = m[new]["mAP50_core"] - m[old]["mAP50_core"]; da = m[new]["mAP50_all"] - m[old]["mAP50_all"]
        diffs.append(da)
        lines.append(f"| {s} | {old} | {new} | {dc:+.3f} | {da:+.3f} |")
    lines.append(f"\nPooled H1 difference with all classes: {np.mean(diffs):+.3f}")
    js["H1_all_classes_pooled"] = float(np.mean(diffs))
    lines += ["", "## H3 with all classes", "", "| farm | swap mean (core) | recipe mean (core) | diff (core) | swap mean (all) | recipe mean (all) | diff (all) |",
              "|---|---|---|---|---|---|---|"]
    js["H3_all_classes"] = {}
    for s, (sw, rc) in H3.items():
        m = scores(s)["models"]
        f = lambda names, k: float(np.mean([m[n][k] for n in names]))
        sc, rcc, sa, ra = f(sw, "mAP50_core"), f(rc, "mAP50_core"), f(sw, "mAP50_all"), f(rc, "mAP50_all")
        lines.append(f"| {s} | {sc:.3f} | {rcc:.3f} | {sc - rcc:+.3f} | {sa:.3f} | {ra:.3f} | {sa - ra:+.3f} |")
        js["H3_all_classes"][s] = {"core": sc - rcc, "all": sa - ra}
    lines += ["", "Classes with only a few boxes on a farm's test trees (for example 1-4 at Johor) make the all-class mean",
              "noisy; that is why the prelock restricts the primary metric to core classes with at least 10 boxes."]
    write("all_class", "\n".join(lines) + "\n", js)


# ------------------------------------------------------------------ per-tree
def model_cache(site, name, sha):
    P = dl.site_paths(site)
    cache = P["preds"] / f"{name}_{sha[:12]}_e{dl.EVALUATOR_VERSION}.npz"
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    cands = []
    for d in ["models", "runs", "runs_seq", "data", "freeze", "freeze_v0"]:
        if (ROOT / d).exists():
            cands += list((ROOT / d).rglob(f"*{sha[:8]}*.onnx"))
    if name.startswith("v") and (ROOT / "models" / f"{name}.onnx").exists():
        cands.insert(0, ROOT / "models" / f"{name}.onnx")
    for p in cands:
        if dl.sha256_file(p) == sha:
            print(f"  {site}: no cache for {name}, running {p.name}")
            return dl.run_model(p, P, name)[1]
    raise SystemExit(f"{site}: no prediction cache and no ONNX file for {name} (sha {sha[:12]}). "
                     f"Put the ONNX under models/ or runs*/ and run again.")


def map_core(recs, core_idx):
    return dl.maps_from(recs, core_idx)[0]


def signflip_p(d):
    """Exact one-sided p-value for mean(d) > 0 under random sign flips (2^n assignments)."""
    d = np.asarray(d, float)
    n = len(d)
    if n > 20:
        rng = np.random.default_rng(0)
        signs = rng.choice([-1, 1], size=(200000, n))
    else:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = (signs * np.abs(d)).mean(1)
    return float(np.mean(null >= d.mean() - 1e-12)), 2.0 ** -n if n <= 20 else None


def per_tree():
    lines = ["# Per-tree differences (exploratory, not pre-registered)", "",
             "mAP50-core computed on each test tree's photographs alone, with the farm's core classes (a class absent",
             "from a tree is left out of that tree's mean). H1: newer minus older deployed model. H3: mean of the three",
             "swap runs minus mean of the three recipe runs (deployed model plus two re-runs). Tests are exact one-sided",
             "sign-flip tests on the per-tree differences; with n trees the smallest possible p is 1/2^n.",
             "Leave-one-tree-out recomputes the farm-level difference (all photographs pooled) without each tree.", ""]
    js = {}
    pooled = {"H1": [], "H3": []}
    for site, old, new in H1_SITES:
        d = scores(site); P, _ = dl.check_lock(type("A", (), {"site": site})())
        core_idx = [IDX[c] for c in d["core_classes_used"]]
        swaps, recipe = H3[site]
        names = [old, new] + swaps + recipe
        recs = {n: dl.per_image_records(P, model_cache(site, n, d["models"][n]["sha256"])) for n in names}
        trees = sorted({r["tree"] for r in recs[new]})
        by = {n: defaultdict(list) for n in names}
        for n in names:
            for r in recs[n]:
                by[n][r["tree"]].append(r)
        rows, h1, h3 = [], [], []
        for t in trees:
            m = {n: map_core(by[n][t], core_idx) for n in names}
            a = m[new] - m[old]
            b = np.mean([m[n] for n in swaps]) - np.mean([m[n] for n in recipe])
            ngt = sum(int(np.isin(r["gcls"], core_idx).sum()) for r in by[new][t])
            rows.append((t, len(by[new][t]), ngt, m[old], m[new], a, b)); h1.append(a); h3.append(b)
        loo_h1, loo_h3 = [], []
        for t in trees:
            keep = lambda n: [r for r in recs[n] if r["tree"] != t]
            loo_h1.append(map_core(keep(new), core_idx) - map_core(keep(old), core_idx))
            loo_h3.append(np.mean([map_core(keep(n), core_idx) for n in swaps]) - np.mean([map_core(keep(n), core_idx) for n in recipe]))
        p1, pmin = signflip_p(h1); p3, _ = signflip_p(h3)
        pooled["H1"] += h1; pooled["H3"] += h3
        lines += [f"## {site.capitalize()} ({old} → {new})", "",
                  f"| tree | photos | core boxes | {old} | {new} | H1 diff | H3 diff |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {t} | {n} | {g} | {o:.3f} | {w:.3f} | {a:+.3f} | {b:+.3f} |" for t, n, g, o, w, a, b in rows]
        lines += ["", f"H1: {sum(x > 0 for x in h1)}/{len(h1)} trees positive, mean {np.mean(h1):+.3f}, sign-flip p = {p1:.3f} (smallest possible {pmin:.3f})",
                  f"H3: {sum(x > 0 for x in h3)}/{len(h3)} trees positive, mean {np.mean(h3):+.3f}, sign-flip p = {p3:.3f}",
                  f"Leave-one-tree-out, farm-level H1: {min(loo_h1):+.3f} to {max(loo_h1):+.3f}; H3: {min(loo_h3):+.3f} to {max(loo_h3):+.3f}", ""]
        js[site] = {"trees": trees, "rows": [dict(zip(["tree", "photos", "core_boxes", old, new, "H1", "H3"], map(float, r))) for r in rows],
                    "H1_signflip_p": p1, "H3_signflip_p": p3, "smallest_p": pmin,
                    "loo_H1": [float(x) for x in loo_h1], "loo_H3": [float(x) for x in loo_h3]}
    for k in ("H1", "H3"):
        p, pmin = signflip_p(pooled[k])
        lines.append(f"**Pooled {k}** over {len(pooled[k])} test trees of three farms: {sum(x > 0 for x in pooled[k])} positive, "
                     f"mean {np.mean(pooled[k]):+.3f}, sign-flip p = {p:.4f} (smallest possible {pmin:.5f})")
        js[f"pooled_{k}"] = {"n": len(pooled[k]), "mean": float(np.mean(pooled[k])), "p": p}
    write("per_tree", "\n".join(lines) + "\n", js)


# ------------------------------------------------------------------ D12: Ultralytics pre-processing
def ul_prep(p, imgsz=640):
    """Ultralytics 8.4 validation pre-processing (as in notebooks/diagnose_evaluator_colab.ipynb, which reproduced
    Ultralytics val exactly): OpenCV decode, long side to imgsz with INTER_LINEAR (ceil), LetterBox(scaleup=False), BGR->RGB."""
    import cv2
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    h0, w0 = im.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        im = cv2.resize(im, (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)), interpolation=cv2.INTER_LINEAR)
    h1, w1 = im.shape[:2]
    try:
        from ultralytics.data.augment import LetterBox
        lb = LetterBox(new_shape=(imgsz, imgsz), scaleup=False)
        prm = lb.get_params({"img": im}); out = lb(image=im); left, top = prm["left"], prm["top"]
    except Exception:                       # same arithmetic as Ultralytics LetterBox(center=True, scaleup=False)
        dw, dh = (imgsz - w1) / 2, (imgsz - h1) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        out = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = np.ascontiguousarray(out[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, (w1, h1, left, top)


def post(p, conf=0.001, iou=0.7, max_det=300):
    cs = p[:, 4:]; i, j = np.nonzero(cs > conf)
    s, c, xywh = cs[i, j], j, p[i, :4]
    if not len(s):
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    if len(s) > MAX_NMS:
        k = np.argsort(-s, kind="stable")[:MAX_NMS]; s, c, xywh = s[k], c[k], xywh[k]
    b = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    keep = nms(b + c[:, None] * MAX_WH, s, iou, max_det)
    return b[keep].astype(float), s[keep].astype(float), c[keep].astype(int)


def ul_records(site, version):
    P = dl.site_paths(site)
    det = Detector(ROOT / "models" / f"{version}.onnx")
    recs = []
    for p in images_in(P["test"] / "images"):
        x, (w1, h1, left, top) = ul_prep(p, det.imgsz)
        b, s, c = post(det.session.run(None, {det.input_name: x})[0][0].T)
        g = read_yolo(P["test"] / "labels" / f"{p.stem}.txt"); g = np.zeros((0, 5)) if g is None else g
        gb = xywhn_to_xyxy_px(g, w1, h1) + np.array([left, top, left, top])
        gc = dl.merge_cls(g[:, 0]); pc = dl.merge_cls(c)
        recs.append({"tree": dl.tree_of(p.stem), "tp": match_tp(gc, gb, pc, b, 0.5, s), "conf": s, "pcls": pc, "gcls": gc})
    return recs


def ul_preproc():
    vl = dl.versions_log()
    for v in ["v0", "v1", "v2", "v3"]:
        p = ROOT / "models" / f"{v}.onnx"
        if not p.exists() or dl.sha256_file(p) != vl[v]["sha256"]:
            raise SystemExit(f"models/{v}.onnx missing or not the registered {v}")
    lines = ["# H1 with Ultralytics pre-processing (exploratory sensitivity analysis promised in D12)", "",
             "Same models, test sets, labels, evaluator and core classes as the main H1; only the pre-processing differs:",
             "OpenCV decoding, long side resized to 640 with INTER_LINEAR, Ultralytics LetterBox (what training used),",
             "instead of the server's PIL bilinear resize (what growers receive). Tree-level bootstrap, 2000 replicates, seed 0.", "",
             "| farm | older | newer | server: older / newer / diff | Ultralytics: older / newer / diff | 95% CI (Ultralytics diff) |",
             "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    js, per_farm_boot, diffs = {}, [], []
    for site, old, new in H1_SITES:
        d = scores(site); core_idx = [IDX[c] for c in d["core_classes_used"]]
        print(f"  {site}: {old} and {new} with Ultralytics pre-processing …")
        r_old, r_new = ul_records(site, old), ul_records(site, new)
        mo, mn = map_core(r_old, core_idx), map_core(r_new, core_idx)
        so, sn = d["models"][old]["mAP50_core"], d["models"][new]["mAP50_core"]
        trees = sorted({r["tree"] for r in r_new})
        by_o, by_n = defaultdict(list), defaultdict(list)
        for r in r_old: by_o[r["tree"]].append(r)
        for r in r_new: by_n[r["tree"]].append(r)
        boot = np.empty(B)
        for b in range(B):
            samp = rng.choice(trees, size=len(trees), replace=True)
            boot[b] = map_core([r for t in samp for r in by_n[t]], core_idx) - map_core([r for t in samp for r in by_o[t]], core_idx)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        diffs.append(mn - mo); per_farm_boot.append(boot)
        lines.append(f"| {site} | {old} | {new} | {so:.3f} / {sn:.3f} / {sn - so:+.3f} | {mo:.3f} / {mn:.3f} / {mn - mo:+.3f} | {lo:+.3f} to {hi:+.3f} |")
        js[site] = {"server": {old: so, new: sn}, "ultralytics": {old: mo, new: mn}, "ul_diff": mn - mo, "ul_ci95": [float(lo), float(hi)]}
    pb = np.nanmean(np.vstack(per_farm_boot), 0)
    lo, hi = np.nanpercentile(pb, [2.5, 97.5])
    lines += ["", f"Pooled H1 with Ultralytics pre-processing: {np.mean(diffs):+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); "
                  f"with the server pre-processing (main result): see results/summary.md."]
    js["pooled"] = {"ul_diff": float(np.mean(diffs)), "ul_ci95": [float(lo), float(hi)]}
    write("h1_ultralytics_preproc", "\n".join(lines) + "\n", js)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = {"all-class": [all_class], "per-tree": [per_tree], "ul-preproc": [ul_preproc], "all": [all_class, per_tree, ul_preproc]}
    if cmd not in fns:
        raise SystemExit(__doc__)
    for f in fns[cmd]:
        f()
