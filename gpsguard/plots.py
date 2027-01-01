"""
Pictures of the data: a shift on the map, what GPS noise looks like, and every
attack next to the truth. Used for the README (docs/figures/).

Colours: the true track is a neutral grey reference line; what the phone reports
is blue, and the attacked stretch orange (the first two slots of a colour-blind
safe palette). Every figure also says it in words, so colour is never the only cue.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .attacks import UNITS, Attack, apply_attack  # noqa: E402
from .geo import to_xy  # noqa: E402
from .geo import haversine_m  # noqa: E402
from .roads import EDGES, NODES, RoadNetwork  # noqa: E402

TRUTH = "#9aa0a6"
REPORTED = "#257de0"
ATTACKED = "#f47230"
INK = "#1f2328"
MUTED = "#6b7280"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#d0d4d9", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eceef1", "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlecolor": INK, "figure.dpi": 110, "savefig.bbox": "tight", "legend.frameon": False,
})

NAMES_SV = {"jump": "Hopp", "offset": "Förskjutning", "drift": "Drift", "replay": "Replay",
            "freeze": "Fryst position", "inflate": "Uppblåst sträcka", "time_shift": "Tidsförskjutning"}


def km(df: pd.DataFrame, lat="lat", lon="lon"):
    x, y = to_xy(df[lat].to_numpy(), df[lon].to_numpy())
    return np.asarray(x) / 1000, np.asarray(y) / 1000


def draw_roads(ax, net: RoadNetwork):
    for a, b, _ in EDGES:
        xs, ys = net.shapes[(a, b)]
        ax.plot(xs / 1000, ys / 1000, color="#e3e6ea", lw=1.2, zorder=0, solid_capstyle="round")


def shift_map(day: pd.DataFrame, path):
    """One car's shift on the map, and the speed during one customer trip."""
    net = RoadNetwork()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    draw_roads(ax, net)
    x, y = km(day, "true_lat", "true_lon")
    ax.plot(x, y, color=REPORTED, lw=1.4, label="Bilens väg under passet")
    offsets = {"T": (5, -10), "SJ": (5, 3), "BI": (5, 3), "MU": (-6, -11), "AV": (-10, 6), "E4S": (5, -2)}
    for node, (ox, oy) in offsets.items():
        nx, ny = net.xy[node]
        ax.plot(nx / 1000, ny / 1000, "o", color=INK, ms=3)
        ax.annotate(NODES[node][0], (nx / 1000, ny / 1000), xytext=(ox, oy), textcoords="offset points",
                    fontsize=8, color=MUTED, ha="right" if ox < 0 else "left")
    ax.set_aspect("equal")
    ax.set_xlim(-4.5, 6.5)
    ax.set_ylim(-3.5, 7.5)
    ax.set_xlabel("km öster om Stora torget")
    ax.set_ylabel("km norr om Stora torget")
    ax.set_title(f"Ett pass: {day.trip_id.max()} resor, {day.odometer_m.max() / 1000:.0f} km")

    trip = day[(day.phase == "customer")]
    first = trip[trip.trip_id == trip.trip_id.iloc[0]]
    t = (first.t - first.t.iloc[0]) / 60
    ax2.plot(t, first.speed_kmh, color=REPORTED, lw=1.4)
    ax2.set_xlabel("minuter in i resan")
    ax2.set_ylabel("fart enligt telefonen (km/h)")
    ax2.set_title("Farten under en kundresa: trafikljus, kurvor, gränser")
    ax2.set_ylim(0, None)
    fig.savefig(path)
    plt.close(fig)


def noise_figure(day: pd.DataFrame, path):
    """What GPS noise looks like: a standing car, a multipath burst, an outage."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # 1. Standing still
    idle = day[(day.phase == "idle") & (day.benign == "")]
    block = idle[idle.trip_id == idle.trip_id.iloc[0]].head(150)
    x, y = km(block)
    tx, ty = km(block, "true_lat", "true_lon")
    ax = axes[0]
    ax.plot((x - tx[0]) * 1000, (y - ty[0]) * 1000, color=REPORTED, lw=1, marker="o", ms=2)
    ax.plot([0], [0], "o", color=INK, ms=6, label="Där bilen står")
    ax.set_aspect("equal")
    ax.set_title("En stillastående bil \"rör sig\"")
    ax.set_xlabel("meter")
    ax.legend(loc="lower right", fontsize=8)
    # 2. Multipath burst
    mp = day[day.benign == "multipath"]
    if len(mp):
        start = mp.t.iloc[0]
        part = day[(day.t > start - 40) & (day.t < start + 60)]
        err = np.asarray(haversine_m(part.lat, part.lon, part.true_lat, part.true_lon))
        ax = axes[1]
        ax.plot(part.t - start, err, color=REPORTED, lw=1.4, label="Fel i position")
        ax.plot(part.t - start, part.accuracy_m, color=TRUTH, lw=1.2, ls="--", label="Telefonens egen noggrannhet")
        ax.set_title("Flervägsfel i centrum (ofarligt)")
        ax.set_xlabel("sekunder")
        ax.set_ylabel("meter")
        ax.legend(fontsize=8)
    # 3. Outage: reports missing
    gaps = np.diff(day.t.to_numpy())
    i = int(np.argmax(gaps))
    part = day.iloc[max(0, i - 40): i + 40]
    ax = axes[2]
    ax.plot(part.t - day.t.iloc[i], np.ones(len(part)), "|", color=REPORTED, ms=18)
    ax.set_yticks([])
    ax.set_title(f"Avbrott i garage: {gaps[i]:.0f} s utan rapporter")
    ax.set_xlabel("sekunder (varje streck = en rapport)")
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def attack_gallery(clean: pd.DataFrame, path, seed: int = 7):
    """Every attack, on the same kind of drive: truth in grey, reports in blue, attack in orange."""
    examples = {
        "jump": 1500, "offset": 150, "drift": 1.2, "replay": 0, "freeze": 180, "inflate": 35, "time_shift": 60,
    }
    rng = np.random.default_rng(seed)
    moving = clean[clean.phase.isin(["customer", "approach"])]
    trips = [tid for tid, g in moving.groupby("trip_id") if g.t.max() - g.t.min() > 700]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, (kind, strength) in zip(axes.flat, examples.items()):
        trip = trips[list(examples).index(kind) % len(trips)]
        seg = moving[moving.trip_id == trip]
        mid = seg.t.iloc[len(seg) // 3]
        length = {"jump": 45, "freeze": strength}.get(kind, 300)
        attacked = apply_attack(clean, Attack(kind, mid, mid + length, strength, naive_tool=False), rng, 1)
        context = 150 if kind != "jump" else 120
        view = attacked[(attacked.t >= mid - context) & (attacked.t <= mid + length + context)]
        hit = view.attack_id == 1
        tx, ty = km(view, "true_lat", "true_lon")
        x, y = km(view)
        # Thin lines from where the car was to what the phone said, at the same moment
        for i in np.flatnonzero(hit.to_numpy())[::3]:
            ax.plot([tx[i], x[i]], [ty[i], y[i]], color="#c4c9cf", lw=0.6, zorder=1)
        ax.plot(tx, ty, color=TRUTH, lw=3, alpha=0.6, label="Verklig väg", solid_capstyle="round")
        ax.plot(np.where(hit, np.nan, x), np.where(hit, np.nan, y), color=REPORTED, lw=1.2, label="Rapporterat")
        xs, ys = np.where(hit, x, np.nan), np.where(hit, y, np.nan)
        ax.plot(xs, ys, color=ATTACKED, lw=1.6, label="Under attack")
        if kind == "freeze":
            ax.plot(x[hit.to_numpy()][:1], y[hit.to_numpy()][:1], "o", color=ATTACKED, ms=6)
        s = view.loc[hit, "attack_strength"].iloc[0] if hit.any() else strength
        unit = UNITS[kind]
        ax.set_title(f"{NAMES_SV[kind]} ({s:g} {unit})")
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=8)
    ax = axes.flat[-1]
    ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc="center", fontsize=11)
    ax.plot([], [], color="#c4c9cf", lw=0.8, label="Samma ögonblick")
    handles, labels = ax.get_legend_handles_labels() if False else (handles + [ax.lines[-1]], labels + ["Samma ögonblick"])
    ax.legend(handles, labels, loc="center", fontsize=11)
    ax.text(0.5, 0.12, "Axlar i km, inzoomat på attacken.\nTunna linjer: var bilen var och vad\ntelefonen sa vid samma tidpunkt.", ha="center", va="center",
            color=MUTED, fontsize=9, transform=ax.transAxes)
    fig.suptitle("Sju sätt att förfalska GPS", fontweight="bold", color=INK, x=0.02, ha="left")
    fig.savefig(path)
    plt.close(fig)


# ---------- Step 2: results ----------

TOOL_NAMES = {True: "Slarvigt verktyg", False: "Noggrant verktyg"}
TOOL_COLORS = {True: REPORTED, False: ATTACKED}
STRENGTH_LABEL = {"jump": "hopp (m)", "offset": "förskjutning (m)", "drift": "drift (m/s)", "freeze": "fryst (s)",
                  "inflate": "sicksack (m)", "time_shift": "eftersläpning (s)"}


def detection_by_kind(per_tool: pd.DataFrame, path, title: str):
    """Share of attacks caught per kind, naive vs careful tool (horizontal grouped bars)."""
    kinds = [k for k in ["jump", "offset", "drift", "replay", "freeze", "inflate", "time_shift"] if k in per_tool.index]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ypos = np.arange(len(kinds))
    h = 0.36
    for j, naive in enumerate((True, False)):
        vals = [100 * per_tool.loc[k, naive] if naive in per_tool.columns and not np.isnan(per_tool.loc[k, naive]) else np.nan
                for k in kinds]
        y = ypos + (j - 0.5) * (h + 0.04)
        ax.barh(y, vals, height=h, color=TOOL_COLORS[naive], label=TOOL_NAMES[naive])
        for yy, v in zip(y, vals):
            if not np.isnan(v):
                ax.text(v + 1.5, yy, f"{v:.0f} %", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ypos, [NAMES_SV[k] for k in kinds])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, borderaxespad=0.2)
    fig.savefig(path)
    plt.close(fig)


def strength_curves(sweep: pd.DataFrame, path, title: str):
    """Detection rate against attack strength, one small chart per attack, naive vs careful."""
    kinds = list(dict.fromkeys(sweep.kind))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        part = sweep[sweep.kind == kind]
        levels = sorted(part.strength.unique())
        xs = np.arange(len(levels))
        for naive in (True, False):
            rate = [100 * part[(part.strength == s) & (part.naive_tool == naive)].caught.mean() for s in levels]
            ax.plot(xs, rate, color=TOOL_COLORS[naive], lw=2, marker="o", ms=5, label=TOOL_NAMES[naive])
        ax.set_xticks(xs, [f"{s:g}" for s in levels])
        ax.set_xlabel(STRENGTH_LABEL[kind])
        ax.set_title(NAMES_SV[kind], loc="left")
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    for ax in axes.flat[len(kinds):]:
        ax.axis("off")
    axes.flat[0].legend(loc="lower right", fontsize=8.5)
    n = int(sweep.groupby(["kind", "strength", "naive_tool"]).size().min())
    fig.suptitle(title, fontweight="bold", color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.005, f"Varje punkt: {n} attacker inlagda på slumpade ställen i testbilarnas rena körningar.",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


# ---------- Step 3: machine learning ----------

DETECTOR_NAMES = {"rules": "Regler", "forest": "Random Forest", "isolation": "Isolation Forest", "combined": "Regler + Random Forest"}
DETECTOR_COLORS = {"rules": "#257de0", "forest": "#f47230", "isolation": "#00b894", "combined": "#f2a600"}
DETECTOR_STYLE = {"rules": "-", "forest": "-", "isolation": "-", "combined": "--"}


def detector_strength_curves(sweep: pd.DataFrame, path, title: str, naive: bool = False):
    """Detection rate against strength per attack, one line per detector (careful tool by default)."""
    part = sweep[sweep.naive_tool == naive]
    kinds = list(dict.fromkeys(part.kind))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        k = part[part.kind == kind]
        levels = sorted(k.strength.unique())
        xs = np.arange(len(levels))
        for name in ["rules", "forest", "isolation", "combined"]:
            d = k[k.detector == name]
            if d.empty:
                continue
            rate = [100 * d[d.strength == s].caught.mean() for s in levels]
            ax.plot(xs, rate, DETECTOR_STYLE[name], color=DETECTOR_COLORS[name], lw=2, marker="o", ms=4.5,
                    label=DETECTOR_NAMES[name])
        ax.set_xticks(xs, [f"{s:g}" for s in levels])
        ax.set_xlabel(STRENGTH_LABEL[kind])
        ax.set_title(NAMES_SV[kind], loc="left")
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    for ax in axes.flat[len(kinds):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, fontsize=9, bbox_to_anchor=(0.99, 0.985))
    n = int(part.groupby(["detector", "kind", "strength"]).size().min())
    fig.suptitle(title, fontweight="bold", color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.005, f"Noggrant verktyg. Varje punkt: {n} attacker på slumpade ställen i testbilarnas rena körningar. "
             "Alla detektorer har samma falsklarmsbudget.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


FEATURE_GROUPS_SV = [
    ("sig_", "Regelns mätvärde: "), ("value_", "Regelns värde: "), ("rule_", "Regel: "),
]


def importance_chart(importance: pd.Series, path, title: str, top: int = 12):
    """The features that matter most (permutation importance), one bar each."""
    imp = importance.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * top + 1.2))
    ax.barh(np.arange(len(imp)), imp.values, color=REPORTED, height=0.62)
    ax.set_yticks(np.arange(len(imp)), imp.index, fontsize=9)
    for yy, v in enumerate(imp.values):
        ax.text(v, yy, f"  {v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("minskning av average precision när egenskapen blandas om")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, imp.max() * 1.18)
    fig.savefig(path)
    plt.close(fig)
