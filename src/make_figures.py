"""Make the README figures and result tables from the saved result files.

Usage:
    python -m src.make_figures

Needs: results/detector_probabilities.csv (from train_detectors) and results/natural_exam.csv (from natural_exam).
Writes PNGs to docs/figures/ and markdown tables to docs/results_tables.md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.layer2.train_detectors import FLAWS, severity_levels

RESULTS = Path("results")
FIG_DIR = Path("docs/figures")
TABLE_FILE = Path("docs/results_tables.md")
THRESHOLD = 0.5
SIX = [f for f in FLAWS if f != "feature_noise"]     # feature noise has no skill and is retired from the tool

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def md_table(df, fmt="{:.2f}"):
    """A small markdown table from a DataFrame (no extra packages needed)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label(flaw):
    return flaw.replace("_", " ")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RESULTS / "detector_probabilities.csv")
    nat = pd.read_csv(RESULTS / "natural_exam.csv")
    is_clean = (d["true_flaw"] == "clean").to_numpy()
    tables = []

    # ---------- Figure 1: detection by severity ----------
    level = severity_levels(d)
    sev = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for flaw in FLAWS:
        m = d["true_flaw"] == flaw
        rate = (d.loc[m, "p_" + flaw] >= THRESHOLD).groupby(level[m]).mean()
        sev[label(flaw)] = rate.values
        ax.plot(rate.index.astype(int), rate.values, marker="o", linewidth=2,
                linestyle="--" if flaw == "feature_noise" else "-", label=label(flaw))
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1\n(mildest)", "2", "3", "4\n(harshest)"])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("severity of the injected flaw")
    ax.set_ylabel("share of flawed datasets caught")
    ax.set_title("Detection by severity, on datasets never seen in training")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "1_detection_by_severity.png")
    plt.close(fig)
    sev_df = pd.DataFrame(sev, index=[1, 2, 3, 4]).T
    sev_df.index.name = "flaw (rows) / severity (columns)"
    tables.append("## Share of flawed datasets caught, by severity (threshold 0.5)\n\n" + md_table(sev_df))

    # ---------- Figure 2: the trade-off curve ----------
    flawed = d["true_flaw"].isin(SIX).to_numpy()
    flawed_pos = np.where(flawed)[0]

    def curve(detectors):
        cols = d.loc[flawed, "true_flaw"].map({f: i for i, f in enumerate(detectors)}).to_numpy()
        P = d[["p_" + f for f in detectors]].to_numpy()
        xs, ys = [], []
        for t in np.linspace(0.05, 0.95, 37):
            fired = P >= t
            xs.append((~fired[is_clean].any(axis=1)).mean())
            ys.append(fired[flawed_pos, cols].mean())
        return np.array(xs), np.array(ys)

    fig, ax = plt.subplots(figsize=(6.2, 5))
    x7, y7 = curve(FLAWS)
    x6, y6 = curve(SIX)
    ax.plot(x7, y7, color="#999999", linewidth=2, label="all 7 detectors")
    ax.plot(x6, y6, color="#1f77b4", linewidth=2.5, label="6 detectors (feature noise retired)")
    for t, name in [(0.3, "sensitive"), (0.5, "balanced"), (0.7, "strict")]:
        c6 = d[["p_" + f for f in SIX]].to_numpy() >= t
        cols6 = d.loc[flawed, "true_flaw"].map({f: i for i, f in enumerate(SIX)}).to_numpy()
        px, py = (~c6[is_clean].any(axis=1)).mean(), c6[flawed_pos, cols6].mean()
        ax.scatter([px], [py], color="#1f77b4", zorder=5)
        ax.annotate(f"{name}\n(fires at {t})", (px, py), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("healthy datasets correctly left alone")
    ax.set_ylabel("flawed datasets caught")
    ax.set_title("The trade-off: catching flaws vs false alarms")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "2_tradeoff_curve.png")
    plt.close(fig)

    rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        c6 = d[["p_" + f for f in SIX]].to_numpy() >= t
        cols6 = d.loc[flawed, "true_flaw"].map({f: i for i, f in enumerate(SIX)}).to_numpy()
        rows.append({"threshold": t, "healthy left alone": (~c6[is_clean].any(axis=1)).mean(),
                     "flaws caught": c6[flawed_pos, cols6].mean()})
    tables.append("## Threshold trade-off (6 detectors)\n\n" + md_table(pd.DataFrame(rows).set_index("threshold")))

    # ---------- Figure 3: the natural-data exam ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    panels = [(axes[0], "imbalance", nat["minority"] < 0.17, "Imbalance detector", "smaller class under 17%"),
              (axes[1], "missing_values", nat["missing"] >= 0.05, "Missing-values detector", "5% or more cells empty")]
    for ax, col, truth, title, truth_label in panels:
        order = nat.sort_values(col)
        colors = ["#c0392b" if truth.loc[i] else "#95a5a6" for i in order.index]
        ax.barh(order["dataset"], order[col], color=colors)
        ax.axvline(THRESHOLD, color="black", linestyle=":", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("detector confidence")
        ax.set_title(title)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#c0392b"), plt.Rectangle((0, 0), 1, 1, color="#95a5a6")],
                  labels=[f"truly has it ({truth_label})", "does not"], frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Final exam: real datasets that were never part of training", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "3_natural_exam.png")
    plt.close(fig)

    show = nat[["dataset", "rows", "features", "minority", "missing", "imbalance", "missing_values"]].copy()
    show["minority"] = (show["minority"] * 100).round(1).astype(str) + "%"
    show["missing"] = (show["missing"] * 100).round(1).astype(str) + "%"
    show = show.sort_values("dataset").set_index("dataset")
    tables.append("## Natural-data exam: what was measured and what the two checkable detectors said\n\n" + md_table(show))

    # ---------- Figure 4: what can be diagnosed at all ----------
    aucs = {}
    for flaw in FLAWS:
        sub = d[d["true_flaw"].isin([flaw, "clean"])]
        aucs[flaw] = roc_auc_score(sub["true_flaw"] == flaw, sub["p_" + flaw])
    ser = pd.Series(aucs).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#2ca02c" if v >= 0.9 else "#ff9f1c" if v >= 0.7 else "#d62728" for v in ser.values]
    ax.barh([label(f) for f in ser.index], ser.values, color=colors)
    ax.axvline(0.5, color="black", linestyle=":", linewidth=1)
    ax.text(0.505, -0.55, "chance", fontsize=8, va="bottom")
    for y, v in enumerate(ser.values):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel("AUC: flawed datasets vs healthy datasets only (0.5 = cannot tell, 1.0 = perfect)")
    ax.set_title("What can be diagnosed from a single dataset?")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "4_what_can_be_diagnosed.png")
    plt.close(fig)
    auc_df = pd.DataFrame({"AUC vs healthy": ser.sort_values(ascending=False)})
    auc_df.index.name = "detector"
    tables.append("## Can each detector tell its flaw from healthy data? (AUC)\n\n" + md_table(auc_df))

    TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    TABLE_FILE.write_text("# Result tables (generated by src/make_figures.py)\n\n" + "\n\n".join(tables) + "\n")
    print("Figures written to", FIG_DIR)
    print("Tables written to", TABLE_FILE)
    print("\nFlaw vs healthy AUC:")
    print(auc_df.round(2).to_string())


if __name__ == "__main__":
    main()