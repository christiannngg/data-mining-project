"""Turn the saved result tables into paper-ready tables and figures.

Reads the CSVs that notebook 02 writes to ``reports/tables/`` and writes

* ``reports/tables/formatted/``  tables as .csv, .md and .tex (booktabs)
* ``reports/figures/``           figures as .png (300 dpi) and .svg

Run from the repository root:

    uv run python src/data_mining_project/visualization/report_assets.py

Nothing here retrains a model. If a number looks wrong, rerun notebook 02 and
then rerun this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]

# Colors: validated default palette, slots 1 and 2, plus neutrals.
BLUE = "#2a78d6"  # Set A (report-time)
ORANGE = "#eb6834"  # Set B (adds post-investigation fields)
GRAY = "#8a8985"  # baselines
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

MODEL_ORDER = ["Logistic regression", "Decision tree", "Random forest"]
OFFENSE_ORDER = [
    "Aggravated assault",
    "Robbery",
    "Rape",
    "Murder and nonnegligent manslaughter",
]
FEATURE_LABELS = {
    "offense_type": "Offense",
    "location_name": "Location",
    "hour_bin": "Time of day",
    "day_type": "Day type",
    "weapon_type": "Weapon",
    "injury_type": "Injury",
    "num_victims": "Victims",
    "victim_age_group": "Victim age",
    "num_known_offenders": "Known offenders",
    "unknown_offender_flag": "Unknown offender",
    "relationship_group": "Relationship",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def read_table(tables_dir: Path, name: str) -> pd.DataFrame | None:
    path = tables_dir / name
    if not path.exists():
        print(f"  skipped: {name} not found (run notebook 02 first)")
        return None
    return pd.read_csv(path)


def with_ci(value: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def pct_ci(value: float, lo: float, hi: float) -> str:
    return f"{value * 100:.0f}% [{lo * 100:.0f}%, {hi * 100:.0f}%]"


def tex_escape(text: str) -> str:
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                     ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def to_markdown(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows]) + "\n"


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" * 2 + "r" * (len(df.columns) - 2) if len(df.columns) > 2 else "l" * len(df.columns)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(tex_escape(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(tex_escape(str(v)) for v in row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{tex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, out_dir: Path, stem: str, caption: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.md").write_text(f"**{caption}**\n\n" + to_markdown(df))
    (out_dir / f"{stem}.tex").write_text(to_latex(df, caption, f"tab:{stem}"))
    print(f"  wrote {stem}  ({len(df)} rows)")


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_figure(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {stem}.png / .svg")


def dot_with_whisker(ax, x, y, lo, hi, color, label=None, size=6) -> None:
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="o", color=color, ecolor=color,
                elinewidth=1.6, capsize=0, markersize=size, markeredgecolor="white",
                markeredgewidth=1.2, label=label, zorder=3)


def clean_feature(name: str) -> str:
    kind, _, rest = name.partition("__")
    for key in sorted(FEATURE_LABELS, key=len, reverse=True):
        if rest == key:
            return FEATURE_LABELS[key]
        if rest.startswith(key + "_"):
            return f"{FEATURE_LABELS[key]}: {rest[len(key) + 1:]}"
    return rest or name


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def table_model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Model": df["model"],
        "Feature set": df["feature_set"],
        "PR-AUC [95% CI]": [with_ci(a, b, c) for a, b, c in zip(df.pr_auc, df.pr_lo, df.pr_hi)],
        "Lift over baseline [95% CI]": [
            "0 (reference)" if row.model.startswith("Offense-type") else with_ci(row.lift, row.lift_lo, row.lift_hi)
            for row in df.itertuples()
        ],
        "MCC": df["mcc"].map("{:.3f}".format),
        "Balanced acc.": df["balanced_acc"].map("{:.3f}".format),
    })


def table_by_offense(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return pd.DataFrame({
        "Offense": df["offense"],
        "Incidents": df["incidents"].map("{:,}".format),
        "Agencies": df["agencies"].map("{:,}".format),
        "Cleared (%)": (df["cleared_rate"] * 100).map("{:.1f}".format),
        "Set A PR-AUC [95% CI]": [with_ci(*r) for r in zip(df[f"{prefix}_A_pr_auc"], df[f"{prefix}_A_pr_lo"], df[f"{prefix}_A_pr_hi"])],
        "Set A lift [95% CI]": [with_ci(*r) for r in zip(df[f"{prefix}_A_lift"], df[f"{prefix}_A_lift_lo"], df[f"{prefix}_A_lift_hi"])],
        "Set B PR-AUC [95% CI]": [with_ci(*r) for r in zip(df[f"{prefix}_B_pr_auc"], df[f"{prefix}_B_pr_lo"], df[f"{prefix}_B_pr_hi"])],
        "Set B lift [95% CI]": [with_ci(*r) for r in zip(df[f"{prefix}_B_lift"], df[f"{prefix}_B_lift_lo"], df[f"{prefix}_B_lift_hi"])],
    })


def table_ablation(df: pd.DataFrame) -> pd.DataFrame:
    share = [
        "-" if pd.isna(r.share_of_full_gain) or r.feature_set == "Set A"
        else pct_ci(r.share_of_full_gain, r.share_lo, r.share_hi)
        for r in df.itertuples()
    ]
    return pd.DataFrame({
        "Model": df["model"],
        "Feature set": df["feature_set"],
        "PR-AUC [95% CI]": [with_ci(a, b, c) for a, b, c in zip(df.pr_auc, df.pr_lo, df.pr_hi)],
        "Gain over Set A [95% CI]": [
            "0 (reference)" if r.feature_set == "Set A" else with_ci(r.gain_over_A, r.gain_lo, r.gain_hi)
            for r in df.itertuples()
        ],
        "Share of A-to-B gain": share,
    })


def table_folds(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Fold": df["fold"].astype(int),
        "Incidents": df["incidents"].map("{:,}".format),
        "Agencies": df["agencies"],
        "Cleared (%)": (df["share_cleared"] * 100).map("{:.1f}".format),
        "Baseline PR-AUC": df["baseline_offense_rate"].map("{:.3f}".format),
        "RF Set A": df["RF_set_A"].map("{:.3f}".format),
        "RF Set B": df["RF_set_B"].map("{:.3f}".format),
    })


def table_coefficients(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    top_df = df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).head(top)
    return pd.DataFrame({
        "Feature": top_df["feature"].map(clean_feature),
        "Coefficient": top_df["coefficient"].map("{:+.2f}".format),
    })


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_model_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    base = df[df.model.str.startswith("Offense-type")].iloc[0]
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, model in enumerate(models):
        y = len(models) - 1 - i
        for fset, color, dy in (("Set A", BLUE, 0.13), ("Set B", ORANGE, -0.13)):
            row = df[(df.model == model) & (df.feature_set == fset)].iloc[0]
            dot_with_whisker(ax, row.pr_auc, y + dy, row.pr_lo, row.pr_hi, color,
                             label=("Set A (report-time)" if fset == "Set A" else "Set B (adds post-investigation)") if i == 0 else None)
            ax.text(row.pr_hi + 0.004, y + dy, f"{row.pr_auc:.3f}", va="center", fontsize=8.5, color=INK_2)
    ax.axvline(base.pr_auc, color=GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(base.pr_auc + 0.003, len(models) - 0.35, f"Offense-type baseline {base.pr_auc:.3f}",
            ha="left", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models[::-1], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(models) - 0.1)
    ax.set_xlim(base.pr_auc - 0.02, None)
    ax.set_xlabel("PR-AUC on held-out agencies (95% agency-bootstrap interval)")
    ax.set_title("Post-investigation fields add a modest gain on top of report-time features",
                 loc="left", fontsize=11, color=INK, pad=12)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save_figure(fig, out_dir, "fig1_model_comparison")


def fig_lift_by_offense(df: pd.DataFrame, out_dir: Path) -> None:
    df = df.set_index("offense").loc[[o for o in OFFENSE_ORDER if o in set(df.offense)]]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    n = len(df)
    for i, (offense, row) in enumerate(df.iterrows()):
        y = n - 1 - i
        dot_with_whisker(ax, row.pooled_A_lift, y + 0.13, row.pooled_A_lift_lo, row.pooled_A_lift_hi, BLUE,
                         label="Set A" if i == 0 else None)
        dot_with_whisker(ax, row.pooled_B_lift, y - 0.13, row.pooled_B_lift_lo, row.pooled_B_lift_hi, ORANGE,
                         label="Set B" if i == 0 else None)
    ax.axvline(0, color=GRAY, linewidth=1.2, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{o.replace(' and nonnegligent manslaughter', '')}\n(n = {int(r.incidents):,}, {r.cleared_rate * 100:.0f}% cleared)"
                        for o, r in df.iterrows()][::-1], fontsize=9, color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("PR-AUC lift over the offense's clearance rate (95% interval)")
    ax.set_title("Report-time lift is near zero for murder; Set B lift is similar except for rape",
                 loc="left", fontsize=11, color=INK, pad=12)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save_figure(fig, out_dir, "fig2_lift_by_offense")


def fig_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    labels = {"A + suspect identified": "Suspect identified\n(offender count, unknown flag)",
              "A + relationship": "Relationship\n(victim-offender)",
              "Set B": "Both (Set B)"}
    models = [m for m in ("Random forest", "Logistic regression") if m in set(df.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(8.4, 3.4), sharex=True, sharey=True)
    axes = [axes] if len(models) == 1 else list(axes)
    for ax, model in zip(axes, models):
        sub = df[(df.model == model) & (df.feature_set != "Set A")].set_index("feature_set")
        order = [k for k in labels if k in sub.index]
        for i, key in enumerate(order):
            y = len(order) - 1 - i
            row = sub.loc[key]
            color = INK_2 if key == "Set B" else BLUE
            dot_with_whisker(ax, row.gain_over_A, y, row.gain_lo, row.gain_hi, color, size=7)
            ax.text(row.gain_hi + 0.002, y, f"+{row.gain_over_A:.3f}", va="center", fontsize=8.5, color=INK_2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([labels[k] for k in order][::-1], fontsize=9, color=INK)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0, 0.07)
        ax.set_title(model, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("PR-AUC gain over Set A")
        style_axes(ax)
    fig.suptitle("Each post-investigation family recovers most of the gain, and they overlap",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.02)
    save_figure(fig, out_dir, "fig3_ablation")


def fig_folds(df: pd.DataFrame, out_dir: Path) -> None:
    import numpy as np

    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    series = (("baseline_offense_rate", GRAY, "Offense-type baseline"),
              ("RF_set_A", BLUE, "Random forest, Set A"),
              ("RF_set_B", ORANGE, "Random forest, Set B"))
    for k, (col, color, label) in enumerate(series):
        bars = ax.bar(x + (k - 1) * (w + 0.02), df[col], width=w, color=color, label=label,
                      edgecolor="white", linewidth=1.2, zorder=3)
        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.2f}", ha="center",
                    fontsize=7.5, color=INK_2)
    ticks = [f"Fold {int(r.fold)}\n{'Los Angeles only' if r.agencies == 1 else str(int(r.agencies)) + ' agencies'}"
             for r in df.itertuples()]
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=9, color=INK)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("PR-AUC")
    ax.set_title("The largest agency is the hardest fold", loc="left", fontsize=11, color=INK, pad=12)
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
    save_figure(fig, out_dir, "fig4_folds")


def fig_clearance_by_offense(df: pd.DataFrame, out_dir: Path) -> None:
    df = df.set_index("offense").loc[[o for o in OFFENSE_ORDER if o in set(df.offense)]]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    names = [o.replace(" and nonnegligent manslaughter", "") for o in df.index]
    y = list(range(len(df)))[::-1]
    bars = ax.barh(y, df.cleared_rate * 100, color=BLUE, height=0.55, zorder=3)
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{row.cleared_rate * 100:.1f}%  (n = {int(row.incidents):,})", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of incidents cleared (%)")
    ax.set_title("Clearance ranges from 18% for rape to 69% for murder", loc="left", fontsize=11, color=INK, pad=12)
    style_axes(ax)
    save_figure(fig, out_dir, "fig5_clearance_by_offense")


def fig_coefficients(df: pd.DataFrame, out_dir: Path, top: int = 12) -> None:
    top_df = df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).head(top)
    top_df = top_df.iloc[::-1]
    colors = [BLUE if c > 0 else ORANGE for c in top_df.coefficient]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(range(len(top_df)), top_df.coefficient, color=colors, height=0.6, zorder=3)
    ax.axvline(0, color=GRAY, linewidth=1.2)
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df.feature.map(clean_feature), fontsize=9, color=INK)
    ax.set_xlabel("Logistic regression coefficient (Set B)   ← lower clearance | higher clearance →")
    ax.set_title("The unknown-offender flag dominates; coefficients are associations, not causes",
                 loc="left", fontsize=11, color=INK, pad=12)
    style_axes(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    save_figure(fig, out_dir, "fig6_logistic_coefficients")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()

    tables_dir = args.repo_root / "reports" / "tables"
    formatted_dir = tables_dir / "formatted"
    figures_dir = args.repo_root / "reports" / "figures"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})

    print(f"Reading result tables from {tables_dir}")
    models = read_table(tables_dir, "model_results_pooled.csv")
    ablation = read_table(tables_dir, "ablation_results.csv")
    offense = read_table(tables_dir, "per_offense_results.csv")
    folds = read_table(tables_dir, "fold_results.csv")
    coefs = read_table(tables_dir, "logistic_coefficients_set_b.csv")

    print("Tables")
    if models is not None:
        save_table(table_model_comparison(models), formatted_dir, "table3_model_comparison",
                   "Clearance prediction on held-out agencies. Positive class: cleared.")
    if offense is not None:
        save_table(table_by_offense(offense, "pooled"), formatted_dir, "table4_by_offense",
                   "Pooled random forest scored within each offense. Lift is PR-AUC minus the offense's clearance rate.")
        save_table(table_by_offense(offense, "separate"), formatted_dir, "table4b_by_offense_separate_models",
                   "Separate random forest trained for each offense.")
    if ablation is not None:
        save_table(table_ablation(ablation), formatted_dir, "table5_ablation",
                   "Ablation: each post-investigation family added to Set A. The two families overlap, so shares do not add to 100%.")
    if folds is not None:
        save_table(table_folds(folds), formatted_dir, "table6_folds",
                   "PR-AUC within each held-out fold. Fold 0 is Los Angeles alone.")
    if coefs is not None:
        save_table(table_coefficients(coefs), formatted_dir, "table7_logistic_coefficients",
                   "Largest logistic regression coefficients on Set B (associations, not causes).")

    print("Figures")
    if models is not None:
        fig_model_comparison(models, figures_dir)
    if offense is not None:
        fig_lift_by_offense(offense, figures_dir)
        fig_clearance_by_offense(offense, figures_dir)
    if ablation is not None:
        fig_ablation(ablation, figures_dir)
    if folds is not None:
        fig_folds(folds, figures_dir)
    if coefs is not None:
        fig_coefficients(coefs, figures_dir)

    print(f"Done. Tables in {formatted_dir}, figures in {figures_dir}")


if __name__ == "__main__":
    main()
