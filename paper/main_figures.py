"""Figures 1 to 5. Run from the root of the repository: python paper/main_figures.py"""
import numpy as np
import pandas as pd

import common as C
from style import CM, DOT, GREY, INK, KNOWN, LIGHT, NEW, VIO, panel, places_axis, plt, save, tag

OUT = C.ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def slopes(ax, x0, x1, groups, notes, ylabel, xlabel, ylim, pad):
    """Score before and after one visit, against the number of training records."""
    for (before, known, new), (label, dx, dy, ha) in zip(groups, notes):
        ax.plot([x0, x1], [before, known], color=KNOWN, lw=1.6, zorder=2)
        ax.plot([x0, x1], [before, new], color=NEW, lw=1.6, zorder=1)
        ax.plot(x0, before, "o", color=INK, ms=4.6, zorder=3, **DOT)
        ax.plot(x1, known, "o", color=KNOWN, ms=4.6, zorder=4, **DOT)
        ax.plot(x1, new, "o", color=NEW, ms=4.6, zorder=3, **DOT)
        ax.text(x0 + dx, before + dy, label, ha=ha, va="center")
    ax.set_xticks([x0, x1], [x0, x1])
    ax.set(xlim=(x0 - pad[0], x1 + pad[1]), ylim=ylim, ylabel=ylabel, xlabel=xlabel)


def archives(ax, model_places, animal=49, draw=0):
    """The image sequences of one animal in one pair of archives, place by place, and those that a visit adds."""
    t = C.archive_places(draw, animal)
    known = t["same"].index
    order = [*known, *t["many"].index.difference(known)] if model_places == "many" else list(known)
    for x, place in enumerate(order):
        n, extra = t[model_places][place], t["same"].get(place, 0)
        ax.plot([x] * n, np.arange(n), "o", color=INK, ms=4.6, **DOT)
        ax.plot([x] * extra, n + np.arange(extra), "o", color=KNOWN, ms=4.6, **DOT)
    x = len(order) + 0.6
    ax.plot([x] * t["new"].sum(), np.arange(t["new"].sum()), "o", color=NEW, ms=4.6, **DOT)
    ax.set(xlim=(-0.7, x + 0.7), ylim=(-0.6, 7.4))
    ax.set_xticks([(len(order) - 1) / 2, x], [f"{len(order)} known places", "New\nplace"])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return len(order)


def gains(ax, p, top):
    """Gain in recall of the eight animals from each visit to each archive."""
    spread(ax, [p["narrow + known places"] - p["narrow"], p["narrow + new place"] - p["narrow"], p["wide + known places"] - p["wide"], p["wide + new place"] - p["wide"]], (KNOWN, NEW, KNOWN, NEW), ["", "", "", ""], top, pairs=True, at=[0, 1, 2.7, 3.7])
    ax.set_xticks([0.5, 3.2], ["Archive of\n3 places", "Archive of\n7 to 15 places"])
    ax.tick_params(axis="x", length=0)


def fig1():
    f = plt.figure(figsize=(18.4 * CM, 11.9 * CM))
    # A: one pair of archives
    for left, width, k in ((0.35, 3.0, "few"), (4.25, 6.9, "many")):
        ax = panel(f, left, 0.95, width, 3.5)
        n = archives(ax, k)
        ax.set_title(f"Archive of {n} places", fontsize=7, pad=3)
    for x, c, s in ((0.55, INK, "Archive, 30 images"), (3.45, KNOWN, "Return to known places, 12 images"), (7.85, NEW, "Visit to a new place, 12 images")):
        w, h = f.get_size_inches() / CM
        f.text((x + 0.25) / w, 1 - 5.6 / h, s, va="center")
        f.add_artist(plt.Line2D([x / w], [1 - 5.6 / h], marker="o", color=c, ms=4.6, mec="white", mew=0.6, ls="none"))
    # B: recall before and after
    p = C.places("ResNet-50")
    m = p.mean()
    ax = panel(f, 12.75, 0.6, 3.75, 4.6)
    slopes(ax, 30, 42, [(m["narrow"], m["narrow + known places"], m["narrow + new place"]), (m["wide"], m["wide + known places"], m["wide + new place"])],
           [("Archive of\n3 places", 0.8, -0.05, "left"), ("Archive of\n7 to 15 places", -1.6, 0.095, "left")], "Recall at 67 other places", "Images of each animal", (0.2, 0.6), (2.5, 3.0))
    ax.text(42.9, m["narrow + new place"], "New\nplace", va="center")
    ax.text(42.9, m["narrow + known places"], "Known\nplaces", va="center")
    ax.text(42.9, m["wide + new place"], "New or\nknown\nplaces", va="center")
    # C, D: the eight animals, with the last layer and with all weights trained
    for left, q, title, first in ((1.35, p, "Last layer trained", True), (6.35, C.places("whole network"), "All weights trained", False)):
        ax = panel(f, left, 7.2, 4.35, 3.75)
        gains(ax, q, 0.21)
        ax.set_title(title, fontsize=7, pad=3)
        if first:
            ax.set_ylabel("Gain in recall")
        else:
            ax.set_yticklabels([])
        ax.plot([], [], "o", color=NEW, ms=4.4, label="New place", **DOT)
        ax.plot([], [], "o", color=KNOWN, ms=4.4, label="Known places", **DOT)
        if first:
            ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.04), handletextpad=0.1, labelspacing=0.25)
    # E: from one place to fifteen
    ax, c = panel(f, 12.75, 7.2, 5.2, 3.75), C.curve("ResNet-50")
    L = [1, 2, 3, 5, 8, 15]
    for k, col in (("new", NEW), ("return", KNOWN)):
        u = c[k].unstack()
        q = [C.t_interval(u[n]) for n in L]
        ax.fill_between(L, [x["low"] for x in q], [x["high"] for x in q], color=col, alpha=0.18, lw=0)
        ax.plot(L, u.mean(), "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(2.35, 0.146, "Visit to a new place")
    ax.text(1.3, 0.004, "Return to a known place")
    places_axis(ax, L, "Places in the archive")
    ax.set(ylim=(0, 0.165), ylabel="Gain in recall")
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    for x, y, s in ((0.05, 0.1, "A"), (11.55, 0.1, "B"), (0.05, 6.65, "C"), (6.0, 6.65, "D"), (11.55, 6.65, "E")):
        tag(f, x, y, s)
    save(f, OUT, "fig1")


DRAW = 180  # the map of figure 2 shows the first draw in which Nigeria is the known country and Tanzania the new one
NAMES = {"burkina_faso": "Burkina Faso", "cote_d_ivoire": "Côte d’Ivoire", "democratic_republic_of_congo": "DR Congo", "sierra_leone": "Sierra Leone"}


def fig2():
    v = C.Villages("ResNet-50")
    M = {(i, a): v.means(i, a).mean() for i in range(6) for a in range(3)}
    f = plt.figure(figsize=(18.4 * CM, 7.7 * CM))
    # A: the villages, in one of the assignments of the countries
    ax = panel(f, 0.0, 0.75, 5.1, 5.6)
    for _, g in C.read("paper/results/africa_outline.csv").groupby("part"):
        ax.fill(g.lon, g.lat, facecolor="#f4f4f4", edgecolor="#a8a8a8", lw=0.5, zorder=0)
    d, q = C.read("paper/results/villages_by_cell.csv"), v.draws.iloc[DRAW]
    known, new, targets = q.archive.split()[0], q.new, q.targets.split()
    for some, c in ((~d.country.isin([known, new, *targets]), "#c9c9c9"), (d.country.isin(targets), "#707070"), (d.country == known, KNOWN), (d.country == new, NEW)):
        ax.plot(d.lon_cell[some] + 0.25, d.lat_cell[some] + 0.25, "o", color=c, ms=1.75, mec="none", ls="none")
    ax.set_aspect("equal")
    ax.set(xlim=(-19, 53), ylim=(-36.5, 38.5))
    ax.axis("off")
    for y, c, s in ((-6.5, KNOWN, "Known country"), (-13, NEW, "New country"), (-19.5, "#707070", "Test countries"), (-26, "#c9c9c9", "Not used here")):
        ax.plot(-16.5, y, "o", color=c, ms=3.4, mec="none")
        ax.text(-13.8, y, s, va="center")
    # B: before and after one survey
    ax = panel(f, 6.35, 0.6, 3.55, 5.75)
    slopes(ax, 210, 294, [(M[i, 0], M[i, 2], M[i, 1]) for i in (0, 1, 5)],
           [("1 country", 4, -0.0095, "left"), ("2 countries", 4, -0.0095, "left"), ("12 countries", 4, -0.0095, "left")], "Correlation with measured wealth", "Villages in training", (0.5, 0.66), (18, 8))
    ax.text(300, M[0, 1] - 0.0045, "New\ncountry", va="center")
    ax.text(300, M[0, 2], "Known\ncountry", va="center")
    # C: against the number of countries
    ax = panel(f, 11.95, 0.6, 2.2, 5.75)
    for arm, col in ((1, NEW), (2, KNOWN)):
        r = [v.estimate([(1, i, arm), (-1, i, 0)]) for i in range(6)]
        ax.fill_between(C.LEVELS, [q["jack_low"] for q in r], [q["jack_high"] for q in r], color=col, alpha=0.18, lw=0)
        ax.plot(C.LEVELS, [q["mean"] for q in r], "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(1.5, 0.082, "New country")
    ax.text(0.95, 0.0035, "Known country")
    places_axis(ax, C.LEVELS, "Countries in the archive")
    ax.set(ylim=(0, 0.105), ylabel="Gain in correlation")
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
    # D: every target country
    ax = panel(f, 16.05, 0.6, 2.25, 5.75)
    d = pd.DataFrame({p: v.means(i, 1) - v.means(i, 2) for i, p in ((0, 1), (2, 3), (5, 12))}, index=[NAMES.get(c, c.capitalize()) for c in v.countries]).sort_values(1)
    y = np.arange(len(d))
    ax.hlines(y, d[12], d[1], color=LIGHT, lw=1.1, zorder=1)
    for p, mk in ((1, dict(color=INK)), (3, dict(color="#8a8a8a")), (12, dict(color="white", mec=INK, mew=0.7))):
        ax.plot(d[p], y, "o", ms=3.7, ls="none", **({"mec": "white", "mew": 0.4} | mk), label=str(p), zorder=2 + (p == 12))
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y, d.index, fontsize=5.6)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(-0.004, 0.07), ylim=(-0.7, 22.7), xlabel="Advantage of the\nnew country")
    ax.set_xticks([0, 0.03, 0.06])
    for x, s in ((0.05, "A"), (5.15, "B"), (10.85, "C"), (14.25, "D")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig2")


def account_points():
    """Every comparison with a controlled number of places: advantage predicted from the archives alone, and measured."""
    rows = []
    for model in C.MODELS:
        c = C.curve(model)
        sets = [("Camera traps", 15, 6, c.base.groupby("places").mean(), c.advantage.unstack())]
        v = C.Villages(model)
        r = [v.estimate([(1, i, 1), (-1, i, 2)]) for i in range(6)]
        sets.append(("Village wealth", 210, 84, pd.Series([v.means(i, 0).mean() for i in range(6)], C.LEVELS), r))
        for name, images, test in (("Land use, 30 images", 30, 1), ("Land use, 30 images (second test)", 30, 2), ("Land use, 90 images", 90, 2)):
            g = C.every_level(C.land(model, images, test))
            sets.append((name, images // 2, 6, g.base.groupby("places").mean(), g.advantage.unstack()))
        for name, n, visit, base, adv in sets:
            B, pred = C.account(base.index, base.to_numpy(), n, visit)
            for i, p in enumerate(base.index):
                q = adv[i] if isinstance(adv, list) else C.t_interval(adv[p])
                lo, hi = (q["jack_low"], q["jack_high"]) if isinstance(adv, list) else (q["low"], q["high"])
                rows.append(dict(data=name, model=model, places=p, units_in_archive=n, units_in_visit=visit, score_of_archive=base[p], B=B, predicted_advantage=pred[i], measured_advantage=q["mean"], low_95=lo, high_95=hi))
    return pd.DataFrame(rows)


def forecasts(t):
    """The same predictions when B comes only from the archives of at most p places, which is all that a team with p places can score."""
    rows = []
    for _, g in t.groupby(["data", "model"], sort=False):
        g = g.sort_values("places")
        for i in range(1, len(g)):
            q, r = g.iloc[:i + 1], g.iloc[i]
            B, pred = C.account(q.places, q.score_of_archive, r.units_in_archive, r.units_in_visit)
            rows.append(dict(data=r.data, model=r.model, places=r.places, B=B, predicted_advantage=pred[-1], measured_advantage=r.measured_advantage))
    return pd.DataFrame(rows)


def agreement(t):
    e = t.measured_advantage - t.predicted_advantage
    return dict(n=len(t), R2=1 - (e ** 2).sum() / ((t.measured_advantage - t.measured_advantage.mean()) ** 2).sum(), slope=(t.measured_advantage @ t.predicted_advantage) / (t.predicted_advantage ** 2).sum(), mean_abs=e.abs().mean())


def fig3():
    t = account_points()
    print("agreement with the line of equality:", {k: round(float(x), 4) for k, x in agreement(t).items()})
    f = plt.figure(figsize=(18.4 * CM, 6.45 * CM))
    look = {"ResNet-50": dict(color=INK, marker="o", ms=4.4, line="-"), "ViT-B/16": dict(color=VIO, marker="s", ms=4.0, line=(0, (4, 2)))}
    # A: all training sets of the village test on one scale
    ax, (d, fits) = panel(f, 1.35, 0.8, 3.3, 4.4), C.collapse()
    g, (b, r2) = d[(d.data == "Village wealth") & (d.model == "ResNet-50")], fits["Village wealth", "ResNet-50"]
    print("collapse, villages, ResNet-50: R2 = %.4f" % r2)
    for n in (210, 294):
        x = np.array([0.04, 1.02])
        ax.plot(x, b[0] + b[1] * x + b[2] / n, color=GREY, lw=0.9, zorder=1)
    for arm, c, lab in ((0, INK, "Archive alone"), (2, KNOWN, "+ known country"), (1, NEW, "+ new country")):
        q = g[g.arm == arm]
        ax.plot(q.concentration, q.score, "o", color=c, ms=4.4, label=lab, zorder=3 if arm == 1 else 2, **DOT)
    ax.text(0.66, b[0] + b[1] * 0.66 + b[2] / 294 + 0.004, "294 villages", ha="left", va="bottom")
    ax.text(0.62, b[0] + b[1] * 0.62 + b[2] / 210 - 0.004, "210 villages", ha="right", va="top")
    ax.set(xlabel="Concentration of the\ntraining data", ylabel="Correlation with measured wealth", xlim=(0, 1.05), ylim=(0.505, 0.665))
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0.52, 0.56, 0.6, 0.64])
    ax.legend(loc="upper right", bbox_to_anchor=(1.13, 1.04), handletextpad=0.1, labelspacing=0.2)
    # B, C: the advantage and its prediction
    for left, name, title, label, top, ticks in ((6.1, "Camera traps", "Animals at camera traps", "Places in the archive", 0.14, [0, 0.05, 0.1]), (10.25, "Village wealth", "Wealth of villages", "Countries in the archive", 0.078, [0, 0.02, 0.04, 0.06])):
        ax, u = panel(f, left, 0.8, 3.0, 4.4), t[t.data == name]
        for k, (model, g) in enumerate(u.groupby("model")):
            L, w = g.places.to_numpy(), look[model]
            x = np.linspace(L[0], L[-1], 200)
            ax.plot(x, g.predicted_advantage.iloc[0] * L[0] / x, color=w["color"], lw=1.3, ls=w["line"], zorder=1)
            z = L * (0.965 if k == 0 else 1.036)
            ax.errorbar(z, g.measured_advantage, [g.measured_advantage - g.low_95, g.high_95 - g.measured_advantage], fmt=w["marker"], color=w["color"], ms=w["ms"], mec="white", mew=0.6, elinewidth=0.9, label=model, zorder=2)
        ax.axhline(0, color=INK, lw=0.6)
        places_axis(ax, list(L), label)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_ylim(-0.12 * top, top)
        ax.set_yticks(ticks)
        ax.set_xlim(L[0] * 0.82, L[-1] * 1.2)
        if name == "Camera traps":
            ax.set_ylabel("Advantage of the new place")
            ax.legend(loc="upper right", bbox_to_anchor=(1.1, 1.0), handletextpad=0.1)
    ax = panel(f, 14.45, 0.8, 3.75, 4.4)
    ins = ax.inset_axes([0.17, 0.66, 0.34, 0.34])
    shape = {"Camera traps": "o", "Village wealth": "D", "Land use, 30 images": "^", "Land use, 30 images (second test)": "^", "Land use, 90 images": "^"}
    for a, lim, ms in ((ax, 0.135, 3.6), (ins, 0.018, 3.0)):
        a.plot([-1, 1], [-1, 1], color=GREY, lw=0.8, zorder=1)
        for (name, model), g in t.groupby(["data", "model"]):
            if a is ins:
                g = g[(g.predicted_advantage < lim) & (g.measured_advantage < lim)]
            a.plot(g.predicted_advantage, g.measured_advantage, shape[name], color=look[model]["color"], ms=ms, mec="white", mew=0.4, ls="none")
        a.set(xlim=(-0.03 * lim, lim), ylim=(-0.06 * lim, lim))
    ins.set_xticks([0, 0.01], ["0", "0.01"], fontsize=6)
    ins.set_yticks([0, 0.01], ["0", "0.01"], fontsize=6)
    ins.tick_params(length=2)
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_yticks([0, 0.05, 0.1])
    ax.set(xlabel="Predicted from the archives alone", ylabel="Measured advantage")
    for mk, lab in (("o", "Camera traps"), ("D", "Villages"), ("^", "Land use")):
        ax.plot([], [], mk, color="#555555", ms=3.6, mec="white", mew=0.4, label=lab)
    ax.legend(loc="lower right", bbox_to_anchor=(1.07, -0.03), handletextpad=0.1, labelspacing=0.25)
    for x, s in ((0.05, "A"), (4.95, "B"), (9.35, "C"), (13.35, "D")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig3")
    return t


def fig4():
    """Predictions fixed before the experiment (folder locked)."""
    f = plt.figure(figsize=(18.4 * CM, 7.0 * CM))
    look = {"ResNet-50": dict(color=INK, marker="o", ms=4.4), "ViT-B/16": dict(color=VIO, marker="s", ms=4.0)}
    # A: the same money
    ax = panel(f, 1.35, 0.75, 6.3, 4.75)
    ax.axvspan(2.5, 3.5, color="#fdebe2", lw=0, zorder=0)
    ax.text(3, 0.757, "Predicted\nbest", ha="center", va="top")
    for (model, w), ls in zip(look.items(), ("-", (0, (4, 2)))):
        t = C.locked_budget(model)
        ax.plot(range(6), t.predicted, color=w["color"], lw=1.3, ls=ls, zorder=1)
        ax.plot(range(6), t.measured, w["marker"], color=w["color"], ms=w["ms"] + 0.6, zorder=2, **DOT)
        ax.text(1.12, t.measured[2] - 0.0165, model, ha="left", va="center")
    ax.set_xticks(range(6), [f"{k}\n{n}" for k, n in t.villages_each.items()])
    ax.set(xlim=(-0.4, 5.4), ylim=(0.5, 0.76), xlabel="Countries surveyed, and villages in each", ylabel="Correlation with measured wealth")
    ax.set_yticks([0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    ax.set_title("Six ways to spend US$6.2 million", fontsize=7, pad=4)
    ax.plot([], [], color="#555555", lw=1.3, label="Predicted")
    ax.plot([], [], "o", color="#555555", ms=4.6, label="Measured", **DOT)
    ax.legend(loc="lower left", bbox_to_anchor=(0.16, -0.02), labelspacing=0.3, handlelength=1.4)
    # B: camera traps, unequal shares
    ax, c = panel(f, 9.6, 0.75, 3.3, 4.75), C.locked_cameras("ResNet-50")
    spread(ax, [c.large, c.small, c.new], (KNOWN, KNOWN, NEW), ["9", "2", "0"], 0.24)
    ax.text(0.5, 0.232, "Return visit", ha="center", va="top")
    ax.text(2, 0.232, "New place", ha="center", va="top")
    ax.set(ylabel="Gain in recall", xlabel="Sequences that the archive\nholds from the place")
    ax.set_title("Animals at camera traps", fontsize=7, pad=4)
    # C: the 20 advantages in villages
    ax = panel(f, 14.45, 0.75, 3.55, 4.75)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, zorder=1)
    for model, w in look.items():
        t = C.locked_advantages(model)
        ax.plot(t.predicted, t.measured, w["marker"], color=w["color"], ms=w["ms"] - 0.4, label=model, **DOT)
    ax.set(xlim=(0, 0.041), ylim=(0, 0.041), xlabel="Predicted advantage", ylabel="Measured advantage")
    ax.set_xticks([0, 0.02, 0.04])
    ax.set_yticks([0, 0.02, 0.04])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), handletextpad=0.1, labelspacing=0.25)
    ax.set_title("Wealth of villages", fontsize=7, pad=4)
    for x, s in ((0.05, "A"), (8.35, "B"), (13.25, "C")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig4")


def fig5():
    """Hospitals: a forecast from archives alone, posted before the visits were trained."""
    H = C.hospital_code()
    f = plt.figure(figsize=(18.4 * CM, 7.2 * CM))
    look = {"ResNet-50": dict(color=INK, marker="o", ms=4.8), "ViT-B/16": dict(color=VIO, marker="s", ms=4.4)}
    title = lambda s: ax.set_title(s, fontsize=7, pad=14)
    x = np.array([H.CONCENTRATION[n] for n in H.LEVELS])
    ax = panel(f, 1.35, 1.1, 4.75, 4.85)
    title("Hospitals in the archive")
    for model, w in look.items():
        y = C.hospital_means(model).base.groupby("hospitals").mean()
        b, a = np.polyfit(x, y, 1)
        ax.plot([0, 1.04], [a, a + 1.04 * b], color=w["color"], lw=1.2, zorder=1)
        ax.plot(x, y, w["marker"], color=w["color"], ms=w["ms"], **DOT)
        ax.text(0.62, a + 0.62 * b + (0.012 if model != "ResNet-50" else -0.014), model, color=w["color"], ha="left" if model != "ResNet-50" else "right", va="center")
    for n, c in zip(H.LEVELS, x):
        ax.text(c, 0.262, n, ha="center", va="bottom")
    ax.set(xlim=(0, 1.08), ylim=(0.06, 0.26), xlabel="Concentration of the 15 patients", ylabel="Recall at other hospitals")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0.1, 0.15, 0.2, 0.25])
    ax = panel(f, 7.75, 1.1, 4.75, 4.85)
    title("Forecast before the visits, and outcome")
    for model, w in look.items():
        t = C.hospital_curve(model)
        ax.plot(t.index, t.forecast, color=w["color"], lw=1.2, zorder=1)
        k = 0.97 if model == "ResNet-50" else 1.03
        ax.vlines(t.index * k, t.low, t.high, color=w["color"], lw=1.4, zorder=2)
        ax.plot(t.index * k, t["mean"], w["marker"], color=w["color"], ms=w["ms"], label=model, **DOT)
    ax.axhline(0, color=INK, lw=0.6)
    places_axis(ax, list(H.LEVELS), "Hospitals in the archive", 9.6)
    ax.set(ylabel="Advantage of a new hospital")
    ax.plot([], [], color="#555555", lw=1.2, label="Forecast")
    ax.legend(loc="upper right", labelspacing=0.3, handlelength=1.3)
    ax = panel(f, 14.35, 1.1, 3.7, 4.85)
    title("Fewer patients, more hospitals")
    for i, (model, w) in enumerate(look.items()):
        m = C.hospital_means(model)
        one, eight = m["return"].xs(1, level="hospitals"), m.base.xs(8, level="hospitals")
        at = [2.6 * i, 2.6 * i + 1]
        for u, v in zip(one, eight):
            ax.plot(at, [u, v], color=LIGHT, lw=0.8, zorder=1)
        for a, v in zip(at, (one, eight)):
            ax.plot([a] * len(v), v, w["marker"], color=w["color"], ms=2.8, alpha=0.45, **DOT)
            ax.plot(a, v.mean(), w["marker"], color=w["color"], ms=w["ms"] + 1.6, zorder=4, **DOT)
        ax.plot(at, [one.mean(), eight.mean()], color=w["color"], lw=1.6, zorder=3)
        ax.text(np.mean(at), 0.575, model, ha="center", va="bottom", color=w["color"])
    ax.set_xticks([0, 1, 2.6, 3.6], ["1", "8", "1", "8"])
    ax.set(xlim=(-0.5, 4.1), ylim=(0, 0.57), ylabel="Recall at other hospitals", xlabel="Hospitals that supplied\n21 patients (1) or 15 (8)")
    for a, s in ((0.05, "A"), (6.45, "B"), (13.0, "C")):
        tag(f, a, 0.1, s)
    save(f, OUT, "fig5")


def spread(ax, columns, colors, labels, top, pairs=False, at=None):
    """Values of the eight animals, joined by lines, and their means with 95% intervals."""
    at = list(range(len(columns))) if at is None else at
    for i in range(len(columns) - 1):
        if not pairs or i % 2 == 0:
            for u, v in zip(columns[i], columns[i + 1]):
                ax.plot(at[i:i + 2], [u, v], color=LIGHT, lw=0.8, zorder=1)
    for x, v, c in zip(at, columns, colors):
        r = C.t_interval(v)
        ax.plot([x] * len(v), v, "o", color=c, ms=3.0, alpha=0.5, **DOT)
        ax.plot([x, x], [r["low"], r["high"]], color=c, lw=1.7, solid_capstyle="round", zorder=3)
        ax.plot(x, r["mean"], "o", color=c, ms=6, zorder=4, **DOT)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(at, labels)
    ax.set(xlim=(at[0] - 0.55, at[-1] + 0.55), ylim=(-0.03, top))
    ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2])


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
