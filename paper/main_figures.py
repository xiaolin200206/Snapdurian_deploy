"""Figures 1 to 5. Run from the root of the repository: python paper/main_figures.py"""
import numpy as np
import pandas as pd
from scipy import stats

import common as C
from style import CM, DOT, GREY, INK, KNOWN, LIGHT, NEW, VIO, panel, places_axis, plt, save, tag

OUT = C.ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def fig1():
    f = plt.figure(figsize=(18.4 * CM, 6.1 * CM))
    # A: images of a new place against images of the same animals from known places
    ax, c = panel(f, 1.35, 0.75, 3.75, 3.75), C.control()
    for i, (k, col) in enumerate((("new_site", NEW), ("old_same", KNOWN), ("old_random", GREY))):
        r = REGISTERED[k]
        assert abs(c[k].mean() - r[0]) < 1e-4
        ax.plot([i, i], r[1:], color=col, lw=1.5, solid_capstyle="round")
        ax.plot(i, r[0], "o", color=col, ms=6, **DOT)
        ax.text(i + 0.15, r[0] + (0.0032 if i == 2 else 0), f"+{r[0]:.4f}" if i == 2 else f"+{r[0]:.3f}", va="center")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(3), ["New\nplace", "Same\nanimals,\nknown\nplaces", "Random,\nknown\nplaces"])
    ax.set(xlim=(-0.4, 2.75), ylabel="Gain in recall", ylim=(-0.004, 0.04))
    ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.set_title("444 pairs of camera locations", fontsize=7, pad=4)
    # B: untouched locations
    ax = panel(f, 6.75, 0.75, 4.6, 3.75)
    d = C.untouched().groupby("target")[["new_site", "old_same", "new_minus_same"]].mean().sort_values("new_minus_same")
    y = np.arange(len(d))
    ax.hlines(y, d.old_same, d.new_site, color=LIGHT, lw=1.5, zorder=1)
    ax.plot(d.old_same, y, "o", color=KNOWN, ms=4.4, label="Same animals,\nknown places", **DOT)
    ax.plot(d.new_site, y, "o", color=NEW, ms=4.4, label="New place", **DOT)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks([])
    ax.set(ylabel="12 untouched locations", xlabel="Gain in recall", ylim=(-0.7, len(d) - 0.3), xlim=(-0.022, 0.088))
    ax.set_xticks([0, 0.04, 0.08])
    ax.legend(loc="lower right", bbox_to_anchor=(1.09, -0.02), handletextpad=0.1, labelspacing=0.35)
    # C: every animal, against the number of places at which the archive shows it
    ax, h = panel(f, 13.1, 0.75, 5.0, 3.75), C.by_animal()
    h = h[h.pairs >= 5]
    same = h.groupby("places_in_archive").cumcount() - (h.groupby("places_in_archive").places_in_archive.transform("size") - 1) / 2
    x = h.places_in_archive * 1.075 ** same
    ax.vlines(x, h.gain_known_places, h.gain_new_place, color=LIGHT, lw=1.2, zorder=1)
    ax.plot(x, h.gain_known_places, "o", color=KNOWN, ms=4.2, **DOT)
    ax.plot(x, h.gain_new_place, "o", color=NEW, ms=4.2, zorder=3, **DOT)
    ax.axhline(0, color=INK, lw=0.6)
    for a, name, dx, dy, ha in ((148, "Lowland paca", 1.13, 0, "left"), (36, "Impala", 1, 0.022, "center")):
        ax.text(x[a] * dx, max(h.gain_new_place[a], h.gain_known_places[a]) + dy, name, ha=ha, va="center")
    places_axis(ax, [2, 4, 8, 16, 32], "Places at which the archive shows the animal")
    ax.set(xlim=(2.3, 45), ylim=(-0.03, 0.29), ylabel="Gain in recall")
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_title("17 animals at untouched locations", fontsize=7, pad=4)
    for x, s in ((0.05, "A"), (6.05, "B"), (11.8, "C")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig1")


REGISTERED = dict(new_site=(0.0279, 0.0190, 0.0367), old_same=(0.0121, 0.0059, 0.0217), old_random=(0.0004, -0.0011, 0.0019))  # iwildcam/results_species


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


def fig2():
    f = plt.figure(figsize=(18.4 * CM, 6.5 * CM))
    p = C.places("ResNet-50")
    m = p.mean()
    ax = panel(f, 1.25, 0.75, 4.1, 4.5)
    slopes(ax, 30, 42, [(m["narrow"], m["narrow + known places"], m["narrow + new place"]), (m["wide"], m["wide + known places"], m["wide + new place"])],
           [("Archive of\n3 places", 0.8, -0.045, "left"), ("Archive of\n7 to 15 places", -1.6, 0.09, "left")], "Recall at new places", "Images of each animal", (0.2, 0.6), (2.5, 6.5))
    ax.text(42.7, m["narrow + new place"], "New\nplace", va="center")
    ax.text(42.7, m["narrow + known places"], "Known\nplaces", va="center")
    ax.text(42.7, m["wide + new place"], "New or\nknown\nplaces", va="center")
    for j, (title, base, known, new) in enumerate((("Added to 3 places", "narrow", "narrow + known places", "narrow + new place"), ("Added to 7 to 15 places", "wide", "wide + known places", "wide + new place"))):
        ax = panel(f, 7.3 + j * 2.75, 0.75, 2.5, 4.5)
        a, b = p[known] - p[base], p[new] - p[base]
        for u, v in zip(a, b):
            ax.plot([0, 1], [u, v], color=LIGHT, lw=0.9, zorder=1)
        for x, v, c in ((0, a, KNOWN), (1, b, NEW)):
            r = C.t_interval(v)
            ax.plot([x] * len(v), v, "o", color=c, ms=3.4, alpha=0.55, **DOT)
            X = x + (-0.27 if x == 0 else 0.27)
            ax.plot([X, X], [r["low"], r["high"]], color=c, lw=1.6, solid_capstyle="round")
            ax.plot(X, r["mean"], "o", color=c, ms=6, **DOT)
        ax.set(xlim=(-0.6, 1.6), ylim=(0, 0.18))
        ax.set_xticks([0, 1], ["Known\nplaces", "New\nplace"])
        ax.set_yticks([0, 0.05, 0.1, 0.15])
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_ylabel("Gain in recall") if j == 0 else ax.set_yticklabels([])
    ax, c = panel(f, 14.05, 0.75, 4.05, 4.5), C.curve("ResNet-50")
    L = [1, 2, 3, 5, 8, 15]
    for k, col in (("new", NEW), ("return", KNOWN)):
        u = c[k].unstack()
        q = [C.t_interval(u[n]) for n in L]
        ax.fill_between(L, [x["low"] for x in q], [x["high"] for x in q], color=col, alpha=0.18, lw=0)
        ax.plot(L, u.mean(), "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(1.5, 0.152, "Visit to a new place")
    ax.text(1.3, 0.004, "Return to a known place")
    places_axis(ax, L, "Places in the archive")
    ax.set(ylim=(0, 0.165), ylabel="Gain in recall")
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    for x, s in ((0.05, "A"), (6.1, "B"), (12.85, "C")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig2")


NAMES = {"burkina_faso": "Burkina Faso", "cote_d_ivoire": "Côte d’Ivoire", "democratic_republic_of_congo": "DR Congo", "sierra_leone": "Sierra Leone"}


def fig3():
    v = C.Villages("ResNet-50")
    M = {(i, a): v.means(i, a).mean() for i in range(6) for a in range(3)}
    f = plt.figure(figsize=(18.4 * CM, 7.9 * CM))
    ax = panel(f, 1.35, 0.6, 4.5, 6.05)
    slopes(ax, 210, 294, [(M[i, 0], M[i, 2], M[i, 1]) for i in (0, 1, 5)],
           [("1 country", 3, -0.0085, "left"), ("2 countries", 3, -0.0085, "left"), ("12 countries", 3, -0.0085, "left")], "Correlation with measured wealth", "Villages in training", (0.5, 0.66), (16, 42))
    ax.text(299, M[0, 1] - 0.0045, "New\ncountry", va="center")
    ax.text(299, M[0, 2], "Known\ncountry", va="center")
    ax = panel(f, 7.45, 0.6, 4.1, 6.05)
    for arm, col in ((1, NEW), (2, KNOWN)):
        r = [v.estimate([(1, i, arm), (-1, i, 0)]) for i in range(6)]
        y = [q["mean"] for q in r]
        ax.fill_between(C.LEVELS, [q["jack_low"] for q in r], [q["jack_high"] for q in r], color=col, alpha=0.18, lw=0)
        ax.plot(C.LEVELS, y, "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(1.4, 0.086, "Survey in a new country")
    ax.text(0.95, 0.0035, "Survey in a known country")
    places_axis(ax, C.LEVELS, "Countries in the archive")
    ax.set(ylim=(0, 0.105), ylabel="Gain in correlation")
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
    ax = panel(f, 13.55, 0.6, 4.6, 6.05)
    d = pd.DataFrame({p: v.means(i, 1) - v.means(i, 2) for i, p in ((0, 1), (2, 3), (5, 12))}, index=[NAMES.get(c, c.capitalize()) for c in v.countries]).sort_values(1)
    y = np.arange(len(d))
    ax.hlines(y, d[12], d[1], color=LIGHT, lw=1.1, zorder=1)
    for p, mk in ((1, dict(color=INK)), (3, dict(color="#8a8a8a")), (12, dict(color="white", mec=INK, mew=0.7))):
        ax.plot(d[p], y, "o", ms=3.9, ls="none", **({"mec": "white", "mew": 0.4} | mk), label=str(p), zorder=2 + (p == 12))
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y, d.index, fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(-0.004, 0.092), ylim=(-0.7, 22.7), xlabel="Advantage of the new country")
    ax.set_xticks([0, 0.02, 0.04, 0.06])
    ax.legend(title="Countries in\nthe archive", loc="lower right", bbox_to_anchor=(1.06, 0.0), handletextpad=0.1, labelspacing=0.25, title_fontsize=7)
    for x, s in ((0.05, "A"), (6.25, "B"), (11.85, "C")):
        tag(f, x, 0.1, s)
    save(f, OUT, "fig3")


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


def fig4():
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
    save(f, OUT, "fig4")
    return t


def fig5():
    """Predictions fixed before the experiment (folder locked)."""
    f = plt.figure(figsize=(18.4 * CM, 6.6 * CM))
    look = {"ResNet-50": dict(color=INK, marker="o", ms=4.0), "ViT-B/16": dict(color=VIO, marker="s", ms=3.6)}
    # A: the 20 advantages in villages
    ax = panel(f, 1.35, 0.75, 3.75, 4.55)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, zorder=1)
    for model, w in look.items():
        t = C.locked_advantages(model)
        ax.plot(t.predicted, t.measured, w["marker"], color=w["color"], ms=w["ms"], label=model, **DOT)
    ax.set(xlim=(0, 0.041), ylim=(0, 0.041), xlabel="Predicted before the experiment", ylabel="Measured advantage")
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), handletextpad=0.1, labelspacing=0.25)
    ax.set_title("Villages, unequal shares", fontsize=7, pad=4)
    # B: the same money
    ax = panel(f, 6.55, 0.75, 3.55, 4.55)
    for (model, w), ls, dy in zip(look.items(), ("-", (0, (4, 2))), (0.0125, 0.0125)):
        t = C.locked_budget(model)
        ax.plot(range(6), t.predicted, color=w["color"], lw=1.2, ls=ls, zorder=1)
        ax.plot(range(6), t.measured, w["marker"], color=w["color"], ms=w["ms"] + 0.6, zorder=2, **DOT)
        ax.text(3, t.measured[5] + dy, model, color=w["color"], ha="center", va="bottom")
    ax.set_xticks(range(6), [f"{k}\n{n}" for k, n in t.villages_each.items()])
    ax.set(xlim=(-0.4, 5.4), ylim=(0.5, 0.76), xlabel="Countries, and villages in each", ylabel="Correlation with measured wealth")
    ax.set_yticks([0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    ax.set_title("Equal cost, US$6.2 million", fontsize=7, pad=4)
    # C: camera traps, unequal shares
    ax, c = panel(f, 11.5, 0.75, 2.75, 4.55), C.locked_cameras("ResNet-50")
    spread(ax, [c.large, c.small, c.new], (KNOWN, KNOWN, NEW), ["9", "2", "0"], 0.225)
    ax.set(ylabel="Gain in recall", xlabel="Bursts that the archive\nholds from the place")
    ax.set_title("Camera traps", fontsize=7, pad=4)
    # D: the whole network
    p = C.places("whole network")
    ax = panel(f, 15.4, 0.75, 2.8, 4.55)
    spread(ax, [p["narrow + known places"] - p["narrow"], p["narrow + new place"] - p["narrow"], p["wide + known places"] - p["wide"], p["wide + new place"] - p["wide"]], (KNOWN, NEW, KNOWN, NEW), ["Known", "New", "Known", "New"], 0.225, pairs=True, at=[0, 1, 2.6, 3.6])
    ax.set_xticks([0.5, 3.1], ["3 places", "7 to 15\nplaces"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Archive")
    ax.set_title("All weights trained", fontsize=7, pad=4)
    ax.set_yticklabels([])
    ax.plot([], [], "o", color=NEW, ms=4.4, label="New place", **DOT)
    ax.plot([], [], "o", color=KNOWN, ms=4.4, label="Known places", **DOT)
    ax.legend(loc="upper right", bbox_to_anchor=(1.09, 1.03), handletextpad=0.1, labelspacing=0.25)
    for x, s in ((0.05, "A"), (5.35, "B"), (10.35, "C"), (14.75, "D")):
        tag(f, x, 0.1, s)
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
