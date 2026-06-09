"""
baseline_model.py
=================
Phase 3 — Population Baseline Model
Digital Human Twin | Multi-Organ Health Simulation

Reads the cleaned NHANES 2017–2018 dataset produced by preprocess_nhanes.py
and generates a fully reproducible population baseline model including:

    1. Outlier handling  — 1st / 99th percentile winsorization per biomarker
    2. Before vs After   — comparative summary statistics table
    3. Stratified stats  — by sex and by age group (18–39 | 40–59 | 60+)
    4. Distribution plots — histogram + KDE for every biomarker
    5. Correlation heatmap — Pearson matrix across all biomarkers
    6. Exports
         • nhanes_baseline_winsorized.csv
         • nhanes_baseline_statistics.csv

Clinical units (all NHANES Cycle J, 2017–2018):
    LBXALT    ALT, Alanine Aminotransferase     U/L
    LBXAST    AST, Aspartate Aminotransferase   U/L
    LBXSCR    Serum Creatinine                  mg/dL
    LBXGH     Glycohemoglobin (HbA1c)           %
    LBXGLU    Fasting Plasma Glucose             mg/dL
    LBXHSCRP  High-sensitivity CRP              mg/L

Reproducibility:
    No random seeds needed — all operations are deterministic.
    No synthetic data introduced at any stage.

Usage:
    python baseline_model.py

Dependencies:
    pandas, numpy, matplotlib, scipy
    (install: pip install pandas numpy matplotlib scipy)
"""

from __future__ import annotations

import os
import sys
import warnings

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import matplotlib
matplotlib.use("Agg")          # non-interactive backend; safe for all environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV  = os.path.join(BASE_DIR, "nhanes_2017_2018_multi_organ_clean.csv")
OUT_DIR    = os.path.join(BASE_DIR, "baseline_outputs")

# Output file paths
OUT_CSV_WINSORIZED  = os.path.join(OUT_DIR, "nhanes_baseline_winsorized.csv")
OUT_CSV_STATS       = os.path.join(OUT_DIR, "nhanes_baseline_statistics.csv")
OUT_PLOT_DIST       = os.path.join(OUT_DIR, "biomarker_distributions.png")
OUT_PLOT_CORR       = os.path.join(OUT_DIR, "biomarker_correlation_heatmap.png")
OUT_PLOT_GENDER     = os.path.join(OUT_DIR, "stratified_by_gender.png")
OUT_PLOT_AGE        = os.path.join(OUT_DIR, "stratified_by_age_group.png")

os.makedirs(OUT_DIR, exist_ok=True)

# Biomarker columns and their clinical units
BIOMARKERS: dict[str, str] = {
    "LBXALT":   "ALT (U/L)",
    "LBXAST":   "AST (U/L)",
    "LBXSCR":   "Creatinine (mg/dL)",
    "LBXGH":    "HbA1c (%)",
    "LBXGLU":   "Glucose (mg/dL)",
    "LBXHSCRP": "hs-CRP (mg/L)",
}
BIO_COLS = list(BIOMARKERS.keys())

# Winsorization percentile bounds (no data leakage — computed per column from data)
WINSOR_LOW  = 1    # 1st percentile lower bound
WINSOR_HIGH = 99   # 99th percentile upper bound

# Age group labels and bin edges
AGE_BINS   = [18, 40, 60, 200]
AGE_LABELS = ["18–39", "40–59", "60+"]

# Sex labels (NHANES coding: 1 = Male, 2 = Female)
SEX_MAP = {1.0: "Male", 2.0: "Female"}

# Colour palette
PALETTE = {
    "Male":   "#4a90d9",
    "Female": "#e8616e",
    "18–39":  "#56c2a0",
    "40–59":  "#f0a500",
    "60+":    "#8e6bbf",
    "all":    "#455a64",
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load cleaned dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load the pre-cleaned NHANES CSV and validate required columns."""
    if not os.path.exists(INPUT_CSV):
        print(
            f"ERROR: Input file not found:\n  {INPUT_CSV}\n"
            "Run preprocess_nhanes.py first to generate it.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)

    missing = [c for c in BIO_COLS + ["SEQN", "RIDAGEYR", "RIAGENDR"] if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns from:\n  {INPUT_CSV}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Winsorization (outlier handling)
# ─────────────────────────────────────────────────────────────────────────────

def winsorize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clip each biomarker column at its 1st and 99th sample percentiles.

    This preserves the real distribution shape while capping extreme values
    that would distort baseline statistics.  No rows are deleted; no synthetic
    values are introduced — only boundary values from the same real dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with biomarker columns.

    Returns
    -------
    df_wins : pd.DataFrame
        Winsorized copy of the input dataframe.
    clip_bounds : pd.DataFrame
        DataFrame documenting the [low, high] clip boundary per biomarker.
    """
    df_wins = df.copy()
    records = []

    for col in BIO_COLS:
        lo = np.percentile(df[col].dropna(), WINSOR_LOW)
        hi = np.percentile(df[col].dropna(), WINSOR_HIGH)
        df_wins[col] = df_wins[col].clip(lower=lo, upper=hi)
        records.append({"biomarker": col, "p01_lower_clip": lo, "p99_upper_clip": hi})

    clip_bounds = pd.DataFrame(records).set_index("biomarker")
    return df_wins, clip_bounds


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Summary statistics (before vs after winsorization)
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Compute descriptive statistics for all biomarker columns.

    Returns
    -------
    pd.DataFrame
        Columns: count, mean, std, min, p01, p25, median, p75, p99, max
    """
    rows = []
    for col in BIO_COLS:
        s = df[col].dropna()
        rows.append({
            "dataset":  label,
            "biomarker": col,
            "unit":      BIOMARKERS[col],
            "n":         int(s.count()),
            "mean":      round(s.mean(), 3),
            "std":       round(s.std(), 3),
            "min":       round(s.min(), 3),
            "p01":       round(s.quantile(0.01), 3),
            "p25":       round(s.quantile(0.25), 3),
            "median":    round(s.median(), 3),
            "p75":       round(s.quantile(0.75), 3),
            "p99":       round(s.quantile(0.99), 3),
            "max":       round(s.max(), 3),
            "skewness":  round(float(stats.skew(s)), 3),
            "kurtosis":  round(float(stats.kurtosis(s)), 3),
        })
    return pd.DataFrame(rows)


def print_before_after(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Pretty-print a side-by-side before vs after winsorization table."""
    sep = "─" * 80
    print(f"\n{'BEFORE vs AFTER WINSORIZATION':^80}")
    print("─" * 80)

    for col in BIO_COLS:
        b = before[before["biomarker"] == col].iloc[0]
        a = after[after["biomarker"] == col].iloc[0]
        label = BIOMARKERS[col]
        print(f"\n  {label}")
        print(f"  {'Metric':<12} {'BEFORE':>12}  {'AFTER':>12}  {'Δ':>10}")
        print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}")
        for metric in ["mean", "std", "min", "max", "skewness"]:
            delta = round(a[metric] - b[metric], 3)
            delta_str = f"{delta:+.3f}"
            print(f"  {metric:<12} {b[metric]:>12.3f}  {a[metric]:>12.3f}  {delta_str:>10}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Stratified statistics
# ─────────────────────────────────────────────────────────────────────────────

def add_strata(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'sex_label' and 'age_group' columns for stratified analysis."""
    df = df.copy()
    df["sex_label"] = df["RIAGENDR"].map(SEX_MAP)
    df["age_group"] = pd.cut(
        df["RIDAGEYR"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    ).astype(str)
    return df


def stratified_summary(df: pd.DataFrame, stratum_col: str) -> pd.DataFrame:
    """
    Compute mean ± SD for each biomarker within each stratum.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with biomarker columns and stratum column added.
    stratum_col : str
        Column to group by (e.g. 'sex_label' or 'age_group').

    Returns
    -------
    pd.DataFrame
        Long-format table: stratum × biomarker → mean, std, n
    """
    rows = []
    for group, gdf in df.groupby(stratum_col, observed=True):
        for col in BIO_COLS:
            s = gdf[col].dropna()
            rows.append({
                stratum_col:  group,
                "biomarker":  col,
                "unit":       BIOMARKERS[col],
                "n":          int(s.count()),
                "mean":       round(s.mean(), 3),
                "std":        round(s.std(), 3),
                "median":     round(s.median(), 3),
                "p25":        round(s.quantile(0.25), 3),
                "p75":        round(s.quantile(0.75), 3),
            })
    return pd.DataFrame(rows)


def print_stratified(df_strat: pd.DataFrame, stratum_col: str, title: str) -> None:
    """Print a formatted stratified summary table."""
    strata = df_strat[stratum_col].unique()
    print(f"\n{'═'*80}")
    print(f"  STRATIFIED BASELINE: {title.upper()}")
    print(f"{'═'*80}")

    for col in BIO_COLS:
        label = BIOMARKERS[col]
        print(f"\n  {label}")
        print(f"  {'Stratum':<12} {'n':>6}  {'Mean':>10}  {'SD':>10}  {'Median':>10}")
        print(f"  {'-'*12}  {'-'*4}  {'-'*8}  {'-'*8}  {'-'*8}")
        for s in strata:
            row = df_strat[(df_strat[stratum_col] == s) & (df_strat["biomarker"] == col)]
            if row.empty:
                continue
            r = row.iloc[0]
            print(f"  {str(s):<12}  {r['n']:>6}  {r['mean']:>10.3f}  {r['std']:>10.3f}  {r['median']:>10.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Plots
# ─────────────────────────────────────────────────────────────────────────────

# Shared plot style
plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     10,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.titlesize":     11,
    "axes.titleweight":   "bold",
    "figure.facecolor":   "#f8f9fa",
    "axes.facecolor":     "#f8f9fa",
    "grid.color":         "#dee2e6",
    "grid.linewidth":     0.6,
})


def plot_distributions(df_raw: pd.DataFrame, df_wins: pd.DataFrame) -> None:
    """
    Histogram + KDE overlay for each biomarker.
    Shows raw (light) and winsorized (solid) distributions side by side.
    """
    n_cols = 3
    n_rows = int(np.ceil(len(BIO_COLS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle(
        "NHANES 2017–2018 | Biomarker Distributions\n"
        "Gray = Pre-winsorization  |  Blue = Post-winsorization (P1–P99)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    axes = axes.flatten()

    for i, (col, unit_label) in enumerate(BIOMARKERS.items()):
        ax = axes[i]

        raw_vals  = df_raw[col].dropna()
        wins_vals = df_wins[col].dropna()

        # Raw histogram (background)
        ax.hist(
            raw_vals, bins=50, density=True,
            color="#b0bec5", alpha=0.45, label="Pre-winsorization", edgecolor="none",
        )
        # Winsorized histogram
        ax.hist(
            wins_vals, bins=50, density=True,
            color="#4a90d9", alpha=0.65, label="Post-winsorization", edgecolor="none",
        )

        # KDE curve for winsorized
        if wins_vals.nunique() > 5:
            kde_x = np.linspace(wins_vals.min(), wins_vals.max(), 300)
            kde   = stats.gaussian_kde(wins_vals)
            ax.plot(kde_x, kde(kde_x), color="#1a3c6e", linewidth=1.8)

        # Vertical lines: mean and median
        ax.axvline(wins_vals.mean(),   color="#e74c3c", linewidth=1.4, linestyle="--", label=f"Mean {wins_vals.mean():.2f}")
        ax.axvline(wins_vals.median(), color="#27ae60", linewidth=1.4, linestyle=":",  label=f"Median {wins_vals.median():.2f}")

        ax.set_title(f"{unit_label}")
        ax.set_xlabel(unit_label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8, frameon=False)
        ax.yaxis.grid(True)

    # Hide unused axes if BIO_COLS is not a perfect multiple of n_cols
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_PLOT_DIST, dpi=150, bbox_inches="tight")
    
    # [DASHBOARD SYNC] Save individual plots for the UI cards
    for i, (col, unit_label) in enumerate(BIOMARKERS.items()):
        if col not in ["LBXSCR", "LBXALT"]: continue
        
        fig_sub, ax_sub = plt.subplots(figsize=(6, 4))
        vals = df_wins[col].dropna()
        ax_sub.hist(vals, bins=40, color="#4a90d9", alpha=0.7)
        ax_sub.set_title(unit_label, fontweight="bold")
        ax_sub.set_facecolor("#f8f9fa")
        
        name = "creatinine" if col == "LBXSCR" else "alt"
        path = os.path.join(OUT_DIR, f"distribution_{name}.png")
        plt.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig_sub)
        print(f"  Saved UI Component → {path}")

    plt.close()
    print(f"  Saved → {OUT_PLOT_DIST}")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Pearson correlation heatmap for all biomarkers (winsorized data)."""
    corr = df[BIO_COLS].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    # Colour range centred at 0
    vmax = max(abs(corr.values[corr.values < 1.0]))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    short_labels = [BIOMARKERS[c].split("(")[0].strip() for c in BIO_COLS]
    ax.set_xticks(range(len(BIO_COLS)))
    ax.set_yticks(range(len(BIO_COLS)))
    ax.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(short_labels, fontsize=10)

    # Annotate cells
    for r in range(len(BIO_COLS)):
        for c in range(len(BIO_COLS)):
            val = corr.values[r, c]
            text_color = "white" if abs(val) > 0.5 else "#2d2d2d"
            ax.text(c, r, f"{val:.3f}", ha="center", va="center",
                    fontsize=9.5, color=text_color, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Pearson r", fontsize=10)

    ax.set_title(
        "NHANES 2017–2018 | Biomarker Pearson Correlation Matrix\n"
        "(Winsorized data, n=" + f"{len(df):,})",
        fontsize=12, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(OUT_PLOT_CORR, dpi=150, bbox_inches="tight")
    
    # [DASHBOARD SYNC]
    plt.savefig(os.path.join(OUT_DIR, "correlation_matrix.png"), dpi=100, bbox_inches="tight")
    
    plt.close()
    print(f"  Saved → {OUT_PLOT_CORR}")


def plot_stratified_boxplots(df: pd.DataFrame, stratum_col: str,
                              title: str, filepath: str) -> None:
    """
    Grouped box plots for each biomarker, stratified by a given column.

    Parameters
    ----------
    df : pd.DataFrame
        Winsorized dataframe with stratum column added.
    stratum_col : str
        Column to group by ('sex_label' or 'age_group').
    title : str
        Figure title.
    filepath : str
        Output PNG path.
    """
    strata = sorted(df[stratum_col].dropna().unique())
    colours = [PALETTE.get(s, "#607d8b") for s in strata]

    n_cols = 3
    n_rows = int(np.ceil(len(BIO_COLS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    axes = axes.flatten()

    for i, (col, unit_label) in enumerate(BIOMARKERS.items()):
        ax = axes[i]

        data_groups = [df[df[stratum_col] == s][col].dropna().values for s in strata]

        bp = ax.boxplot(
            data_groups,
            patch_artist=True,
            notch=False,
            widths=0.45,
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(linewidth=1.2, color="#555"),
            capprops=dict(linewidth=1.2, color="#555"),
            flierprops=dict(marker="o", markersize=2.5, alpha=0.3,
                            markerfacecolor="#9e9e9e", linestyle="none"),
        )

        for patch, colour in zip(bp["boxes"], colours):
            patch.set_facecolor(colour)
            patch.set_alpha(0.82)

        ax.set_xticklabels(strata, fontsize=10)
        ax.set_title(unit_label)
        ax.set_ylabel(unit_label)
        ax.yaxis.grid(True)

        # Sample size annotation
        for j, grp_data in enumerate(data_groups):
            ax.text(j + 1, ax.get_ylim()[0], f"n={len(grp_data):,}",
                    ha="center", va="bottom", fontsize=7.5, color="#555")

    # Legend
    legend_handles = [
        Line2D([0], [0], color=colours[k], linewidth=6, label=strata[k])
        for k in range(len(strata))
    ]
    fig.legend(handles=legend_handles, loc="upper right",
               ncol=len(strata), fontsize=10, frameon=False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Export
# ─────────────────────────────────────────────────────────────────────────────

def export_outputs(df_wins: pd.DataFrame, stats_df: pd.DataFrame) -> None:
    """Save the winsorized dataset and baseline statistics table to CSV."""
    df_wins.to_csv(OUT_CSV_WINSORIZED, index=False)
    print(f"  Saved → {OUT_CSV_WINSORIZED}")

    stats_df.to_csv(OUT_CSV_STATS, index=False)
    print(f"  Saved → {OUT_CSV_STATS}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    print(f"\n{'═'*70}")
    print(f"  {title}")
    print(f"{'═'*70}")


def main() -> None:
    print("\n" + "═" * 70)
    print("  Phase 3 — Population Baseline Model | Digital Human Twin")
    print("  NHANES 2017–2018 | Multi-Organ Biomarker Baseline")
    print("═" * 70)

    # ── 1. Load ───────────────────────────────────────────────────────────────
    _section("STEP 1 | Load Cleaned Dataset")
    df = load_data()

    # ── 2. Pre-winsorization statistics ───────────────────────────────────────
    _section("STEP 2 | Pre-Winsorization Statistics")
    stats_before = compute_stats(df, label="Pre-Winsorization")
    print(stats_before[["biomarker", "unit", "n", "mean", "std",
                          "min", "max", "skewness"]].to_string(index=False))

    # ── 3. Winsorize ─────────────────────────────────────────────────────────
    _section("STEP 3 | Winsorization (P1 – P99 per biomarker)")
    df_wins, clip_bounds = winsorize(df)
    print("\n  Clip boundaries applied:")
    print(clip_bounds.round(3).to_string())

    # ── 4. Post-winsorization statistics + before/after comparison ────────────
    _section("STEP 4 | Post-Winsorization Statistics + Before/After Comparison")
    stats_after = compute_stats(df_wins, label="Post-Winsorization")
    print_before_after(stats_before, stats_after)
    print("  Post-winsorization full table:")
    print(stats_after[["biomarker", "unit", "n", "mean", "std",
                         "min", "max", "skewness"]].to_string(index=False))

    # ── 5. Add strata ─────────────────────────────────────────────────────────
    _section("STEP 5 | Adding Stratification Columns")
    df_wins = add_strata(df_wins)
    sex_counts = df_wins["sex_label"].value_counts()
    age_counts = df_wins["age_group"].value_counts().sort_index()
    print(f"\n  Sex distribution:")
    for k, v in sex_counts.items():
        pct = 100 * v / len(df_wins)
        print(f"    {k:<10}: {v:,}  ({pct:.1f}%)")
    print(f"\n  Age group distribution:")
    for k, v in age_counts.items():
        pct = 100 * v / len(df_wins)
        print(f"    {k:<10}: {v:,}  ({pct:.1f}%)")

    # ── 6. Stratified summaries ───────────────────────────────────────────────
    _section("STEP 6 | Stratified Baseline Statistics — By Sex")
    sex_stats = stratified_summary(df_wins, "sex_label")
    print_stratified(sex_stats, "sex_label", "By Sex")

    _section("STEP 6 | Stratified Baseline Statistics — By Age Group")
    age_stats = stratified_summary(df_wins, "age_group")
    print_stratified(age_stats, "age_group", "By Age Group")

    # ── 7. Distribution plots ─────────────────────────────────────────────────
    _section("STEP 7 | Generating Distribution Plots")
    plot_distributions(df, df_wins)

    # ── 8. Correlation heatmap ────────────────────────────────────────────────
    _section("STEP 8 | Generating Correlation Heatmap")
    plot_correlation_heatmap(df_wins)

    # ── 9. Stratified box plots ───────────────────────────────────────────────
    _section("STEP 9 | Generating Stratified Box Plots")
    plot_stratified_boxplots(
        df_wins, "sex_label",
        "NHANES 2017–2018 | Biomarker Distributions — Stratified by Sex",
        OUT_PLOT_GENDER,
    )
    plot_stratified_boxplots(
        df_wins, "age_group",
        "NHANES 2017–2018 | Biomarker Distributions — Stratified by Age Group",
        OUT_PLOT_AGE,
    )

    # ── 10. Export ────────────────────────────────────────────────────────────
    _section("STEP 10 | Exporting Outputs")
    # Combine before + after stats into one export table
    combined_stats = pd.concat([stats_before, stats_after], ignore_index=True)
    export_outputs(df_wins, combined_stats)

    # ── Done ──────────────────────────────────────────────────────────────────
    print(f"\n{'═'*70}")
    print(f"  Phase 3 complete.  All outputs written to:")
    print(f"  {OUT_DIR}")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()
