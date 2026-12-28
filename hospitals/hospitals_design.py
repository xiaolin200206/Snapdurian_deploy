"""The design of the hospital test, from the list of images alone (PLAN.md).   python hospitals.py prepare --list train_val_test_split.csv

For each scarce cancer of a draw one hospital of the archive group is the HOME: it is in every archive, and the return visit goes there. The archives are nested:
the hospitals of a smaller archive are in every larger one. The six patients of a visit are the same whatever the archive covers.
"""
import gzip
import json

import numpy as np
import pandas as pd

import hospitals as H
from hospitals import ARCHIVE_SIZE, COUNTS, DESIGN, EVAL_PATIENTS, HERE, LEVELS, MAX_EVAL, N_ARCHIVE, N_CANDIDATES, N_DRAWS, N_REPLICATES, N_SMALL, N_VAL, N_VISIT, PER_PATIENT, R, SMALL, TAG

# patients that the k-th hospital of the nested order must have: the home gives 15 to the archive of one hospital and 6 more to a return visit
NEED = [max([COUNTS[n][k] for n in LEVELS if n > k]) + (N_VISIT if k == 0 else 0) for k in range(max(LEVELS))]
MIN_NEW, MIN_TARGETS = 1, 2


def read_list(path):
    """One row for each image. The code of the hospital is the second field of the barcode of the patient; companies, banks and study groups are left out."""
    L = pd.read_csv(path, dtype=str, keep_default_na=False)
    part = L["path"].str.split("/", expand=True)
    L["key"] = part[2] + "/" + part[3].str.replace(".jpg", "", regex=False)
    L["region"] = part[2] + "/" + part[3].str.split("_").str[0]
    sites = pd.read_csv(HERE / "source_sites.csv", dtype=str, keep_default_na=False).set_index("code")
    code = L["patient"].str[5:7]
    L["hospital"], study = sites["hospital"].reindex(code).to_numpy(), sites["study"].reindex(code).str.lower().str.strip().to_numpy()
    same = L["case"].str.lower().str.replace("_", " ") == study
    same |= (L["case"] == "Colon_Rectum_adenocarcinoma") & np.isin(study, ["colon adenocarcinoma", "rectum adenocarcinoma"])
    if L["hospital"].isna().any() or not same.all():
        raise RuntimeError("A code is missing in the table, or stands for another cancer")
    return L[L["hospital"] != ""].rename(columns={"case": "label"})[["key", "label", "patient", "hospital", "region"]], dict(images_in_list=len(L), patients_in_list=int(L["patient"].nunique()))


def write_gz(frame, path):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as z:
        z.write(frame.to_csv(index=False, lineterminator="\n").encode())


def build(L: pd.DataFrame):
    L = L.copy()
    cancers, hospitals = sorted(L.label.unique()), sorted(L.hospital.unique())
    L["y"], L["h"] = L.label.map({c: i for i, c in enumerate(cancers)}), L.hospital.map({c: i for i, c in enumerate(hospitals)})
    L["order"] = [R.stable_int(TAG, "image", k) for k in L.key]
    L = L.sort_values(["patient", "order"]).reset_index(drop=True)
    L["image"] = np.arange(len(L))
    assert L.key.is_unique and (L.groupby("patient")[["y", "h"]].nunique() == 1).all().all() and L.groupby("patient").size().min() >= PER_PATIENT
    P = L.groupby("patient", sort=True).agg(y=("y", "first"), h=("h", "first"))
    # ten images of each patient, from as many annotated regions as possible: the first image of every region in hashed order, then the second ones
    turn = L.groupby(["patient", "region"]).cumcount()
    first = L.assign(turn=turn).sort_values(["patient", "turn", "order"])
    lists = {p: q.tolist()[:PER_PATIENT] for p, q in first.groupby("patient", sort=True)["image"]}
    cell = {k: sorted(g.index) for k, g in P.groupby(["y", "h"])}
    N = np.zeros((len(cancers), len(hospitals)), np.float32)
    for k, q in cell.items():
        N[k] = len(q)
    U = np.array([[R.stable_int(TAG, "hospital", j, c, modulo=20) for c in hospitals] for j in range(N_CANDIDATES)])
    group = np.select([U < 10, U < 13], [0, 1], 2)  # half of the hospitals for the archives, 15% for visits, 35% as targets
    count = lambda which, least: (group == which).astype(np.float32) @ (N >= least).T.astype(np.float32)  # partitions x cancers
    ok = (count(1, N_VISIT) >= MIN_NEW) & (count(2, EVAL_PATIENTS) >= MIN_TARGETS)
    for least in sorted(set(NEED)):
        ok &= count(0, least) >= sum(x >= least for x in NEED)
    chosen, times = [], np.zeros(len(cancers))
    for _ in range(N_DRAWS):  # partitions in which many cancers can be tested, preferring cancers that the draws chosen so far have tested least
        score = (ok / (1 + times)).sum(1)
        score[chosen] = -1
        chosen.append(int(score.argmax()))
        times += ok[chosen[-1]]
    return L, P, lists, cell, cancers, hospitals, group, ok, chosen, times


def members(L, P, lists, cell, cancers, hospitals, group, ok, chosen):
    out, info = [], []
    flat = lambda patients: [i for p in patients for i in lists[p]]
    for d, j in enumerate(chosen):
        h = lambda *a: R.stable_int(TAG, d, *a)
        a, v, t = (set(np.flatnonzero(group[j] == g).tolist()) for g in (0, 1, 2))
        tested, rows, used = [int(y) for y in np.flatnonzero(ok[j])], [], set()
        for y in tested:
            Q = {k: sorted(cell[y, k], key=lambda p: h("order", p)) for k in range(len(hospitals)) if (y, k) in cell}
            places = []
            for least in NEED:
                places.append(min((k for k in Q if k in a and k not in places and len(Q[k]) >= least), key=lambda k: h("place", y, k)))
            home, fresh = places[0], sorted((k for k in Q if k in v and len(Q[k]) >= N_VISIT), key=lambda k: h("new", y, k))
            goals = sorted(k for k in Q if k in t and len(Q[k]) >= EVAL_PATIENTS)
            for n in LEVELS:
                archive = [p for k, m in zip(places, COUNTS[n]) for p in Q[k][:m]]
                used |= set(archive)
                out += [(d, "archive", n, y, -1, i) for i in flat(archive)]
            for n in SMALL:
                out += [(d, "small", n, y, -1, i) for k in places[:n] for i in flat(Q[k][:N_SMALL // n])]
            new = [fresh[k % len(fresh)] for k in range(N_REPLICATES)]
            for k in range(N_REPLICATES):
                visit = lambda patients: sorted(patients, key=lambda p: h("visit", k, p))[:N_VISIT]
                back = visit(Q[home][COUNTS[1][0]:])
                used |= set(back)
                out += [(d, "new", 0, y, k, i) for i in flat(visit(Q[new[k]]))] + [(d, "return", 0, y, k, i) for i in flat(back)]
            out += [(d, "eval", 0, y, -1, i) for k in goals for i in flat(Q[k][:MAX_EVAL])]
            rows.append(dict(cancer=y, hospitals=[int(k) for k in places], new_hospitals=[int(k) for k in new], targets=[int(k) for k in goals]))
        inside, scarce = L[L.h.isin(a)], L.y[L.h.isin(a)].isin(tested)
        tenth = inside.patient.map({p: h("held", p) % 10 == 0 for p in inside.patient.unique()})  # a tenth of the patients of the other cancers only choose the epoch
        pick = lambda q, what, n: sorted(q.image.tolist(), key=lambda i: h(what, i))[:n]
        size = ARCHIVE_SIZE - N_ARCHIVE * PER_PATIENT * len(tested)
        common = pick(inside[~scarce & ~tenth], "common", ARCHIVE_SIZE - N_SMALL * PER_PATIENT * len(tested))  # the last of them only fill the two smaller archives
        val = pick(inside[(scarce & ~inside.patient.isin(used)) | (~scarce & tenth)], "val", N_VAL)
        out += [(d, "common", 0, -1, -1, i) for i in common[:size]] + [(d, "filler", 0, -1, -1, i) for i in common[size:]] + [(d, "val", 0, -1, -1, i) for i in val]
        info.append(dict(draw=d, partition=int(j), archive=sorted(a), visit=sorted(v), target=sorted(t), cancers=rows))
    return pd.DataFrame(out, columns=["draw", "role", "level", "cancer", "replicate", "image"]), info


def check(M, L, info):
    """The rules of the design, tested on its output."""
    at = L.set_index("image")
    Q = M.assign(h=at.h.reindex(M.image).to_numpy(), p=at.patient.reindex(M.image).to_numpy(), y=at.y.reindex(M.image).to_numpy())
    for d, g in Q.groupby("draw"):
        A, V, T = (set(info[d][k]) for k in ("archive", "visit", "target"))
        assert not A & V and not (A | V) & T
        assert set(g[g.role.isin(["archive", "small", "return", "common", "filler", "val"])].h) <= A and set(g[g.role == "new"].h) <= V and set(g[g.role == "eval"].h) <= T
        assert (g.role == "common").sum() == ARCHIVE_SIZE - N_ARCHIVE * PER_PATIENT * len(info[d]["cancers"]) and (g.role == "val").sum() == N_VAL
        assert (g.role == "filler").sum() == (N_ARCHIVE - N_SMALL) * PER_PATIENT * len(info[d]["cancers"]) and not set(g[g.role == "filler"].image) & set(g[g.role == "common"].image)
        assert not set(g[g.role == "val"].p) & set(g[g.role != "val"].p)
        s = g[g.cancer >= 0]
        assert (s.y == s.cancer).all() and not set(g[g.role.isin(["common", "filler"])].y) & set(s.cancer)
        for r in info[d]["cancers"]:
            q, before = s[s.cancer == r["cancer"]], set()
            every = set(q[q.role == "archive"].p)
            for n in LEVELS:
                a = q[(q.role == "archive") & (q.level == n)]
                size = a.drop_duplicates("p").groupby("h").size()
                assert a.image.is_unique and len(a) == N_ARCHIVE * PER_PATIENT and [int(size[k]) for k in r["hospitals"][:n]] == list(COUNTS[n]) and len(size) == n and before <= set(size.index)
                before = set(size.index)
                if n in SMALL:
                    b = q[(q.role == "small") & (q.level == n)]
                    assert set(b.image) <= set(a.image) and b.image.is_unique and b.drop_duplicates("p").groupby("h").size().tolist() == [N_SMALL // n] * n and len(b) == N_SMALL * PER_PATIENT
            for k in range(N_REPLICATES):
                b, v = q[(q.role == "return") & (q.replicate == k)], q[(q.role == "new") & (q.replicate == k)]
                assert all(len(x) == N_VISIT * PER_PATIENT and x.image.is_unique and x.p.nunique() == N_VISIT and x.h.nunique() == 1 for x in (b, v))
                assert set(b.h) == {r["hospitals"][0]} and not set(b.p) & every and set(v.h) == {r["new_hospitals"][k]}
            e = q[q.role == "eval"]
            assert sorted(e.h.unique()) == r["targets"] and len(r["targets"]) >= MIN_TARGETS and e.groupby("h").p.nunique().min() >= EVAL_PATIENTS


def freeze(L, source: dict):
    L, P, lists, cell, cancers, hospitals, group, ok, chosen, times = build(L)
    M, info = members(L, P, lists, cell, cancers, hospitals, group, ok, chosen)
    check(M, L, info)
    used = np.sort(M.image.unique())
    M["image"] = np.searchsorted(used, M.image.to_numpy())
    I = L.set_index("image").loc[used, ["key", "y", "h", "patient"]].rename(columns={"h": "hospital"}).reset_index(drop=True)
    DESIGN.mkdir(exist_ok=True)
    write_gz(M, DESIGN / "members.csv.gz")
    write_gz(I, DESIGN / "images.csv.gz")
    (DESIGN / "design.json").write_text(json.dumps(dict(version=TAG, dataset=H.DATASET, revision=H.REVISION, cancers=cancers, hospitals=hospitals, levels=LEVELS, patients_by_hospital={str(n): COUNTS[n] for n in LEVELS}, draws=info, small_archives=dict(patients=N_SMALL, hospitals=SMALL),
        archive_size=ARCHIVE_SIZE, n_visit_patients=N_VISIT, images_per_patient=PER_PATIENT, n_replicates=N_REPLICATES, seeds=[0, 1, 2], eval_patients=[EVAL_PATIENTS, MAX_EVAL], candidates=N_CANDIDATES,
        members_sha256=R.sha256_file(DESIGN / "members.csv.gz"), images_sha256=R.sha256_file(DESIGN / "images.csv.gz"), **source), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    digest = R.sha256_file(DESIGN / "design.json")
    (DESIGN / "DESIGN_SHA256.txt").write_text(f"{digest}  design.json\n", encoding="utf-8")
    print(f"{len(cancers)} cancers, {len(hospitals)} hospitals, {len(P)} patients of hospitals; {len(I)} images in the design")
    for r in info:
        print(f"  draw {r['draw']}: {len(r['cancers'])} scarce cancers, {len(r['archive'])}/{len(r['visit'])}/{len(r['target'])} hospitals, {sum(len(x['targets']) for x in r['cancers'])} cancer x target pairs, {((M.draw == r['draw']) & (M.role == 'eval')).sum()} test images")
    print("Draws in which each cancer is scored:", {cancers[i]: int(x) for i, x in enumerate(times) if x})
    print(f"{len({k for r in info for x in r['cancers'] for k in x['targets']})} target hospitals\nDesign SHA-256: {digest}")
    return M, I, info


def prepare(args) -> None:
    if (DESIGN / "design.json").exists() and not args.force:
        print(f"Frozen design exists ({R.sha256_file(DESIGN / 'design.json')}); keeping it.")
        return
    L, source = read_list(args.list)
    from pathlib import Path
    freeze(L, dict(source, list_sha256=R.sha256_file(Path(args.list)), source_sites_sha256=R.sha256_file(HERE / "source_sites.csv")))
