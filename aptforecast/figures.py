"""The two pictures and the replay page in docs/. Needs the forecast part to have run."""
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .exfil import surprise
from .features import WARM_UP, cross_department, fan_out_ratio, outgoing
from .simulate import DEPT_OF, HOSTS, N_PC, STAGES, simulate

INK, SOFT, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
REST = np.array([h for h in range(len(HOSTS)) if DEPT_OF[h] != 6 or h >= N_PC])


def blocks(stage):
    edges = np.flatnonzero(np.diff(stage)) + 1
    for a, b in zip([0, *edges], [*edges, len(stage)]):
        yield int(a), int(b), int(stage[a])


def overview(w, path):
    ratio, _ = fan_out_ratio(w)
    foreign = cross_department(w)[:, (w.users.department != "IT").to_numpy()].max(1)
    sent = outgoing(w).reshape(w.days, 24, -1).sum(1)[:, w.notes["staging_id"]] / 1e6
    rows = [(ratio[:, REST].max(1), "Reaching more computers than usual\n(highest fan-out ratio outside IT)"),
            (foreign, "One account in foreign systems\n(highest cross-department score)"),
            (sent, f"MB sent to the internet\nby {w.notes['staging']}")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw=dict(hspace=0.5))
    stage = w.truth.stage.to_numpy()
    for ax, (y, title) in zip(axes, rows):
        for a, b, s in blocks(stage):
            if s:
                ax.axvspan(a, b, color="#000000", alpha=0.03 + 0.03 * (s % 2), lw=0)
        begin = 0 if ax is axes[2] else WARM_UP
        ax.plot(np.arange(begin, w.days) + 0.5, y[begin:], color=BLUE, lw=1.8, solid_joinstyle="round")
        if begin:
            ax.text(begin / 2, 0.06, "learning what\nis usual", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=SOFT)
        ax.set_title(title.replace("\n", " "), loc="left", fontsize=10, color=INK)
        ax.set_ylim(0)
        ax.set_xlim(0, w.days)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    ends = [-99, -99, -99]                  # labels go to the lowest line with room
    for a, b, s in blocks(stage):
        if s:
            middle, half = (a + b) / 2, 0.55 * len(STAGES[s])
            line = next((i for i, e in enumerate(ends) if middle - half > e), 2)
            ends[line] = middle + half
            axes[0].annotate(STAGES[s], (middle, 1), xycoords=("data", "axes fraction"), xytext=(0, 20 + 12 * line), textcoords="offset points",
                             ha="center", fontsize=9, color=SOFT)
    axes[-1].set_xlabel("day")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def heatmap(w, path):
    h = w.notes["staging_id"]
    table = outgoing(w)[:, h].reshape(w.days, 24).T / 1e6
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(np.log10(table + 0.01), aspect="auto", cmap=BLUES, origin="lower", extent=(0, w.days, 0, 24), vmin=-2, vmax=2.5, interpolation="nearest")
    theft = [(a, b) for a, b, s in blocks(w.truth.stage.to_numpy()) if s == 5]
    for a, b in theft:
        ax.plot([a, b], [24.5, 24.5], color=INK, lw=2, clip_on=False)
        ax.text((a + b) / 2, 25.1, "theft", ha="center", va="bottom", fontsize=9)
    ax.set_yticks([0, 6, 12, 18, 24], ["0:00", "6:00", "12:00", "18:00", "24:00"])
    ax.set_xlabel("day")
    ax.tick_params(length=0)
    ax.set_title(f"What {w.notes['staging']} sent to the internet, hour by hour", loc="left", fontsize=11, pad=22)
    bar = fig.colorbar(im, ax=ax, ticks=[-2, 0, 2], pad=0.02)
    bar.ax.set_yticklabels(["none", "1 MB", "100 MB"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def replay(kept, limits):
    """The first four test hospitals, whatever happened in them."""
    out = []
    for k in kept[:4]:
        w = simulate(k["seed"], 120, k["attack"])
        assert (w.truth.stage.to_numpy() == k["stage"]).all()
        ratio, count = fan_out_ratio(w)
        people = np.flatnonzero((w.users.department != "IT").to_numpy())
        foreign = cross_department(w)[:, people]
        day = outgoing(w).reshape(w.days, 24, -1).sum(1)
        odd = surprise(np.log1p(day))
        facts = []
        for d in range(w.days):
            a, b, c = REST[ratio[d, REST].argmax()], foreign[d].argmax(), REST[(odd[d, REST] * (day[d, REST] > 5e6)).argmax()]
            facts.append([HOSTS[a], int(count[d, a]), round(float(ratio[d, a]), 1),
                          f"u{people[b]:03d}", w.users.department[people[b]], round(float(foreign[d, b]), 1),
                          HOSTS[c], round(float(day[d, c] / 1e6), 1), round(float(odd[d, c]), 1)])
        out.append(dict(stage=k["stage"].tolist(), facts=facts, chain=np.round(k["chain"], 3).tolist(), forest=np.round(k["forest"], 3).tolist()))
    return dict(stages=STAGES, limits=limits, hospitals=out)


def draw(root):
    saved = pickle.loads((root / ".cache" / "forecast.pickle").read_bytes())
    kept = saved["hospitals"]
    # the first test hospital that goes through every stage
    pick = next(k for k in kept if set(k["stage"]) == set(range(6)))
    w = simulate(pick["seed"], 120)
    overview(w, root / "docs" / "attack.png")
    heatmap(w, root / "docs" / "theft.png")
    data = replay(kept, {m: saved["result"]["models"][m]["warning"]["limit"] for m in ("chain", "forest")})
    page = (root / "docs" / "page.html").read_text(encoding="utf-8")
    (root / "docs" / "index.html").write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8", newline="\n")
    print("example hospital", pick["seed"], "replayed", [k["seed"] for k in kept[:4]])
