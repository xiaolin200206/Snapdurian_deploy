"""Figures S1 to S8. Run from the root of the repository: python paper/supplementary_figures.py"""
import numpy as np
import pandas as pd

import common as C
import main_figures as M
from style import CM, DOT, GREY, INK, KNOWN, LIGHT, NEW, VIO, panel, places_axis, plt, save, tag

OUT = M.OUT


def places_figure(name, model):
    f = plt.figure(figsize=(18.4 * CM, 6.5 * CM))
    p = C.places(model)
    m = p.mean()
    ax = panel(f, 1.25, 0.75, 4.1, 4.5)
    M.slopes(ax, 30, 42, [(m["narrow"], m["narrow + known places"], m["narrow + new place"]), (m["wide"], m["wide + known places"], m["wide + new place"])],
             [("Archive of\n3 places", 0.8, -0.03, "left"), ("Archive of\n7 to 15 places", -1.6, 0.045, "left")], "Recall at new places", "Images of each animal", (0.44, 0.68), (2.5, 6.5))
    ax.text(42.7, m["narrow + new place"] + 0.003, "New\nplace", va="center")
    ax.text(42.7, m["narrow + known places"] - 0.003, "Known\nplaces", va="center")
    ax.text(42.7, m["wide + new place"] + 0.008, "New or\nknown\nplaces", va="center")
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
        ax.set(xlim=(-0.6, 1.6), ylim=(0, 0.125))
        ax.set_xticks([0, 1], ["Known\nplaces", "New\nplace"])
        ax.set_yticks([0, 0.04, 0.08, 0.12])
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_ylabel("Gain in recall") if j == 0 else ax.set_yticklabels([])
    ax, c = panel(f, 14.05, 0.75, 4.05, 4.5), C.curve(model)
    L = [1, 2, 3, 5, 8, 15]
    for k, col in (("new", NEW), ("return", KNOWN)):
        u = c[k].unstack()
        q = [C.t_interval(u[n]) for n in L]
        ax.fill_between(L, [x["low"] for x in q], [x["high"] for x in q], color=col, alpha=0.18, lw=0)
        ax.plot(L, u.mean(), "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(1.6, 0.143, "Visit to a new place")
    ax.text(1.3, 0.003, "Return to a known place")
    places_axis(ax, L, "Places in the archive")
    ax.set(ylim=(0, 0.165), ylabel="Gain in recall")
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    for x, s in ((0.05, "A"), (6.1, "B"), (12.85, "C")):
        tag(f, x, 0.1, s)
    save(f, OUT, name)


ARMS = [("few", "base", "3 places"), ("few", "same", "3 places + known"), ("few", "new", "3 places + new"), ("many", "base", "7 to 15 places"), ("many", "same", "7 to 15 places + known"), ("many", "new", "7 to 15 places + new")]


def alarms(model):
    t = C.read(f"iwildcam/results_overnight/false_alarms_places_{C.MODELS[model]}.csv")
    return t.pivot(index="animal", columns=["archive", "arm"])


def fig_s2():
    f = plt.figure(figsize=(12.1 * CM, 6.6 * CM))
    for j, (col, scale, lab, lim) in enumerate((("alarm", 1000, "False alarms per 1000 images of other subjects", (0, 6.5)), ("f1", 1, "F1 score at the natural mix of images", (0.3, 0.8)))):
        ax = panel(f, 3.3 + j * 4.5, 0.6, 4.0, 4.7)
        for (model, c, mk, dy) in (("ResNet-50", INK, "o", 0.13), ("ViT-B/16", VIO, "s", -0.13)):
            t = alarms(model)[col] * scale
            for i, (a, b, _) in enumerate(ARMS[::-1]):
                r = C.t_interval(t[a, b])
                ax.plot([r["low"], r["high"]], [i + dy] * 2, color=c, lw=1.2, solid_capstyle="round")
                ax.plot(r["mean"], i + dy, mk, color=c, ms=4.4, label=model if i == 0 else None, **DOT)
        ax.set_yticks(range(6), [x[2] for x in ARMS[::-1]] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set(xlabel=lab if j else "False alarms per\n1000 other images", xlim=lim, ylim=(-0.6, 5.6))
        if j:
            ax.set_xlabel("F1 score at the\nnatural mix of images")
            ax.legend(loc="lower right", bbox_to_anchor=(1.12, 0.9), handletextpad=0.1, ncol=2, columnspacing=0.8)
        tag(f, 0.05 if j == 0 else 7.3, 0.1, "AB"[j])
    save(f, OUT, "figS2")


REGISTERED = dict(new_site=(0.0279, 0.0190, 0.0367), old_same=(0.0121, 0.0059, 0.0217), old_random=(0.0004, -0.0011, 0.0019))  # iwildcam/results_species


def fig_s3():
    """New places and the same animals from known places: an archive as it comes."""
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
    save(f, OUT, "figS3")


def fig_s7():
    f = plt.figure(figsize=(18.4 * CM, 6.4 * CM))
    t = M.account_points()
    look = {"ResNet-50": dict(color=INK, marker="o", ms=4.4, line="-"), "ViT-B/16": dict(color=VIO, marker="s", ms=4.0, line=(0, (4, 2)))}
    for j, (name, title) in enumerate((("Land use, 30 images", "First test, 30 images"), ("Land use, 30 images (second test)", "Second test, 30 images"), ("Land use, 90 images", "Second test, 90 images"))):
        ax, u = panel(f, 1.5 + j * 4.1, 0.8, 3.5, 4.3), t[t.data == name]
        for k, (model, g) in enumerate(u.groupby("model")):
            L, w = g.places.to_numpy(), look[model]
            x = np.linspace(L[0], L[-1], 200)
            ax.plot(x, g.predicted_advantage.iloc[0] * L[0] / x, color=w["color"], lw=1.3, ls=w["line"], zorder=1)
            ax.errorbar(L * (0.965 if k == 0 else 1.036), g.measured_advantage, [g.measured_advantage - g.low_95, g.high_95 - g.measured_advantage], fmt=w["marker"], color=w["color"], ms=w["ms"], mec="white", mew=0.6, elinewidth=0.9, label=model, zorder=2)
        ax.axhline(0, color=INK, lw=0.6)
        places_axis(ax, list(L), "Countries in the archive")
        ax.set_xlim(L[0] * 0.82, L[-1] * 1.2)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set(ylim=(-0.006, 0.022))
        ax.set_yticks([-0.005, 0, 0.005, 0.01, 0.015, 0.02])
        if j == 0:
            ax.set_ylabel("Advantage of the new country (recall)")
            ax.legend(loc="upper right", bbox_to_anchor=(1.08, 1.02), handletextpad=0.1)
        else:
            ax.set_yticklabels([])
    ax = panel(f, 14.5, 0.8, 3.6, 4.3)
    for model in C.MODELS:
        w = look[model]
        for name, fill in (("Land use, 90 images", w["color"]), ("Land use, 30 images (second test)", "white")):
            g = t[(t.data == name) & (t.model == model)]
            ax.plot(g.places, g.score_of_archive, marker=w["marker"], color=w["color"], mfc=fill, mec=w["color"], mew=0.7, ms=4.2, lw=1.1, ls=w["line"])
    ax.text(3.0, 0.112, "90 images", va="center")
    ax.text(3.0, 0.027, "30 images", va="center")
    places_axis(ax, list(g.places), "Countries in the archive")
    ax.set_xlim(1.64, 18)
    ax.set(ylim=(0, 0.21), ylabel="Recall before the visit")
    for x, s in ((0.05, "A"), (5.05, "B"), (9.15, "C"), (13.1, "D")):
        tag(f, x, 0.1, s)
    save(f, OUT, "figS7")


def fig_s4():
    f = plt.figure(figsize=(18.4 * CM, 7.2 * CM))
    v = C.Villages("ViT-B/16")
    ax = panel(f, 1.35, 0.6, 3.9, 4.9)
    for arm, col in ((1, NEW), (2, KNOWN)):
        r = [v.estimate([(1, i, arm), (-1, i, 0)]) for i in range(6)]
        ax.fill_between(C.LEVELS, [q["jack_low"] for q in r], [q["jack_high"] for q in r], color=col, alpha=0.18, lw=0)
        ax.plot(C.LEVELS, [q["mean"] for q in r], "-o", color=col, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.text(1.5, 0.05, "Survey in a new country")
    ax.text(1.1, 0.0015, "Survey in a known country")
    places_axis(ax, C.LEVELS, "Countries in the archive")
    ax.set(ylim=(0, 0.062), ylabel="Gain in correlation")
    ax.set_title("ViT-B/16", fontsize=7, pad=3)
    ax = panel(f, 9.35, 0.6, 3.0, 4.9)
    rows = []
    for metric, lab in (("within", "Differences within countries"), ("published", "Wealth as published"), ("urban", "Urban villages"), ("rural", "Rural villages")):
        for model, c, mk, dy in (("ResNet-50", INK, "o", 0.13), ("ViT-B/16", VIO, "s", -0.13)):
            r = C.Villages(model, metric).estimate([(1, 0, 1), (-1, 0, 2)])
            y = 3 - len(rows) // 2
            rows.append((lab, model, r))
            ax.plot([r["jack_low"], r["jack_high"]], [y + dy] * 2, color=c, lw=1.2, solid_capstyle="round")
            ax.plot(r["mean"], y + dy, mk, color=c, ms=4.4, label=model if y == 0 else None, **DOT)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks([3, 2, 1, 0], ["Differences\nwithin countries", "Wealth as\npublished", "Urban villages,\nas published", "Rural villages,\nas published"])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(-0.004, 0.08), ylim=(-0.6, 3.6), xlabel="Advantage of the new country,\narchive of 1 country")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.1, ncol=2, columnspacing=0.8, borderaxespad=0)
    ax = panel(f, 14.2, 0.6, 3.9, 4.9)
    g = likeness("ResNet-50")
    g["rank"] = g.groupby("target").similarity.rank(method="first")
    q = pd.cut(g["rank"], [0, 5.5, 11, 16.5, 22], labels=False)
    x = g.groupby(["target", q]).gain.mean().unstack()
    r = [C.t_interval(x[i]) for i in range(4)]
    ax.fill_between(range(4), [k["low"] for k in r], [k["high"] for k in r], color=NEW, alpha=0.18, lw=0)
    ax.plot(range(4), [k["mean"] for k in r], "-o", color=NEW, lw=1.6, ms=4.4, mec="white", mew=0.6)
    ax.set_xticks(range(4), ["Least\nalike", "", "", "Most\nalike"])
    ax.set(ylim=(0, 0.05), xlim=(-0.3, 3.3), xlabel="Likeness of the new\ncountry to the target", ylabel="Gain in correlation")
    for a, s in ((0.05, "A"), (5.9, "B"), (12.95, "C")):
        tag(f, a, 0.1, s)
    save(f, OUT, "figS4")
    return rows, r


def likeness(model):
    """Gain from each new country at each target, for an archive of three countries, with their likeness from unlabeled images."""
    v = C.Villages(model)
    S = pd.read_csv(C.ROOT / f"poverty/results_poverty/similarity_{C.MODELS[model]}.csv", index_col=0)
    x = v.S[:, 2, 1] - v.S[:, 2, 0]
    g = pd.DataFrame(dict(source=np.repeat(v.draws.new.to_numpy(), v.T.shape[1]), target=np.array(v.countries)[v.T.ravel()], gain=x.ravel())).groupby(["target", "source"]).gain.mean().reset_index()
    g["similarity"] = [S.loc[a, b] for a, b in zip(g.target, g.source)]
    return g


def fig_s5():
    t, fits = C.collapse()
    f = plt.figure(figsize=(18.4 * CM, 6.4 * CM))
    for j, k in enumerate((("Camera traps", "ResNet-50"), ("Camera traps", "ViT-B/16"), ("Village wealth", "ResNet-50"), ("Village wealth", "ViT-B/16"))):
        ax = panel(f, 1.3 + j * 4.5, 0.8, 3.3, 4.2)
        g, (b, r2) = t[(t.data == k[0]) & (t.model == k[1])], fits[k]
        for arm, c, lab in ((0, INK, "Archive alone"), (2, KNOWN, "With a return visit"), (1, NEW, "With a new place")):
            q = g[g.arm == arm]
            ax.plot(q.concentration, q.score, "o", color=c, ms=4.4, label=lab, zorder=3 if arm == 1 else 2, **DOT)
        for n in g.units.unique():
            x = np.array([0.05, 1.02])
            ax.plot(x, b[0] + b[1] * x + b[2] / n, color=GREY, lw=0.8, zorder=1)
        ax.set_title(f"{k[0]}, {k[1]}", fontsize=7, pad=3)
        ax.set(xlabel="Concentration of the\ntraining data", xlim=(0, 1.05))
        ax.set_xticks([0, 0.5, 1])
        ax.text(0.03, 0.05, f"$R^2$ = {r2:.3f}", transform=ax.transAxes)
        if j == 0:
            ax.set_ylabel("Recall")
            ax.legend(loc="upper right", bbox_to_anchor=(1.12, 1.03), handletextpad=0.1, labelspacing=0.25)
        elif j == 2:
            ax.set_ylabel("Correlation with measured wealth")
        tag(f, 0.05 + j * 4.5, 0.1, "ABCD"[j])
    save(f, OUT, "figS5")
    return t, fits


def simulation():
    t = C.read("paper/results/simulation.csv").groupby(["strength", "countries"])[["base", "new", "return"]].mean()
    t["advantage"] = t["new"] - t["return"]
    d = C.read("paper/results/simulation.csv")
    d["advantage"] = d["new"] - d["return"]
    t["se"] = d.groupby(["strength", "countries"]).advantage.sem()
    for s, g in t.groupby("strength"):
        t.loc[g.index, "predicted"] = C.account(g.index.get_level_values(1), g.base.to_numpy(), 210, 84)[1]
    return t.reset_index()


def fig_s6():
    t = simulation()
    f = plt.figure(figsize=(18.4 * CM, 5.9 * CM))
    for j, (s, g) in enumerate(t.groupby("strength")):
        ax = panel(f, 1.5 + j * 4.3, 0.8, 3.7, 3.9)
        x = np.linspace(1, 12, 200)
        ax.plot(x, g.predicted.iloc[0] / x, color=INK, lw=1.3, zorder=1)
        ax.errorbar(g.countries, g.advantage, 1.96 * g.se, fmt="o", color=INK, ms=4.4, mec="white", mew=0.6, elinewidth=0.9)
        ax.axhline(0, color=INK, lw=0.6)
        places_axis(ax, C.LEVELS, "Countries in the archive")
        ax.set(ylim=(-0.008, 1.15 * t.advantage.max()))
        ax.set_title("Same link in all countries" if s == 0 else f"Links differ, strength {s:g}", fontsize=7, pad=3)
        ax.set_ylabel("Advantage of the new country") if j == 0 else ax.set_yticklabels([])
        tag(f, 0.05 if j == 0 else 1.0 + j * 4.3, 0.1, "ABCD"[j])
    save(f, OUT, "figS6")
    return t


def fig_s8():
    """Two public collections counted in places."""
    f = plt.figure(figsize=(18.4 * CM, 6.9 * CM))
    n = C.read("paper/results/fmow_images_by_country.csv").images.sort_values(ascending=False).to_numpy()
    ax, k = panel(f, 1.35, 0.75, 5.9, 4.9), C.effective_number(n)
    x, y = np.arange(1, len(n) + 1), 100 * n.cumsum() / n.sum()
    ax.plot(x, y, color=INK, lw=1.6)
    half = int((y < 50).sum())
    ax.plot([1, x[half], x[half]], [y[half]] * 2 + [0], color=GREY, lw=0.8, zorder=0)
    ax.plot(x[half], y[half], "o", color=INK, ms=5, **DOT)
    ax.plot(x[-1], 100, "o", color=INK, ms=5, **DOT)
    ax.axvline(k, color=NEW, lw=1.4, zorder=0)
    ax.text(x[half] / 1.12, y[half] + 4, f"{x[half]} countries\nhold half", ha="right", va="bottom")
    ax.text(k * 1.08, 12, f"Worth {k:.0f} countries\n(1/$C$)", color=INK, va="center")
    ax.text(x[-1] * 1.02, 93, f"{len(n)}\ncountries", ha="right", va="top")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1, 10, 100], [1, 10, 100])
    ax.set(xlim=(0.95, 240), ylim=(0, 104), xlabel="Countries, from the one with most images", ylabel="Share of the images (%)")
    ax.set_title(f"Land use from space, {n.sum():,} images", fontsize=7, pad=4)
    ax, t = panel(f, 9.6, 0.75, 8.6, 4.9), C.animals_in_places()
    ax.vlines(t.images, t.effective, t.places, color=LIGHT, lw=0.8, zorder=1)
    ax.plot(t.images, t.places, "o", color="white", ms=3.6, mec=GREY, mew=0.7, ls="none", label="Places that supplied images")
    ax.plot(t.images, t.effective, "o", color=NEW, ms=4.4, label="Places that they are worth (1/$C$)", **DOT)
    ax.text(t.images[47] * 1.09, t.effective[47], "African buffalo", va="center")
    ax.axhline(t.effective.median(), color=NEW, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.text(12800, t.effective.median() * 0.95, f"Median, {t.effective.median():.1f}", ha="right", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log", base=2)
    ax.minorticks_off()
    ax.set_xticks([100, 1000, 10000], ["100", "1000", "10,000"])
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 8, 16, 32, 64])
    ax.set(xlim=(90, 13000), ylim=(0.9, 100), xlabel="Training images of the animal", ylabel="Places")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), handletextpad=0.1, labelspacing=0.3, ncol=2, columnspacing=1.2)
    ax.set_title(f"{len(t)} animals at camera traps", fontsize=7, pad=4)
    for x, s in ((0.05, "A"), (8.35, "B")):
        tag(f, x, 0.1, s)
    save(f, OUT, "figS8")


if __name__ == "__main__":
    places_figure("figS1", "ViT-B/16")
    fig_s2()
    fig_s3()
    fig_s4()
    _, fits = fig_s5()
    print({k: round(float(v[1]), 4) for k, v in fits.items()})
    print(fig_s6().round(4).to_string())
    fig_s7()
    fig_s8()
