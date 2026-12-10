"""Render the six static Phase 1 figures from their exported result tables."""

import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


INK, MUTED, GRID, PAPER = "#172738", "#4D6070", "#DFE7EB", "#FBFCFD"
MODELS = {"gemini": ("Gemini", "#265C99"), "gpt": ("GPT", "#884567")}
OUTCOMES = {True: ("Delta branch", "#157D74"), False: ("Comparison branch", "#A45D0C")}
COHORTS = {"full_training": "Training", "heldout": "Held-out"}
COMPARISON_COLORS = {"count": "#516577", "rate": "#007F79"}


def canvas(title, subtitle, rows, cols, size, *, left=0.17, right=0.97, top=0.79,
           bottom=0.12, wspace=0.30, hspace=0.39):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)
    fig.text(0.045, 0.958, "CHANGE MY VIEW  /  ARGUMENTATIVE ANNOTATIONS", fontsize=9,
             color=MUTED, weight="bold", va="top")
    fig.text(0.045, 0.916, title, fontsize=25, color=INK, weight="bold", va="top")
    fig.text(0.045, 0.861, subtitle, fontsize=10.5, color=MUTED, va="top", linespacing=1.45)
    return fig, axes


def finish(fig, dest, name, note, legend=()):
    if legend:
        fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.04, 0.044),
                   ncols=len(legend), frameon=False, handletextpad=0.55, columnspacing=1.7)
    fig.text(0.045, 0.025, note, color=MUTED, fontsize=8.6, va="bottom")
    fig.savefig(dest / f"{name}.png", dpi=170, facecolor=PAPER)
    plt.close(fig)


def axis_style(ax, title, xlabel="", *, zero=False, title_color=INK):
    ax.set_title(title, loc="left", pad=10, weight="bold", fontsize=12, color=title_color)
    ax.set_xlabel(xlabel, labelpad=8, fontsize=9, color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=5)
    if zero:
        ax.axvline(0, color="#85929B", linewidth=1.1, zorder=1)


def show_rows(ax, labels, show_labels=True):
    y = np.arange(len(labels))
    ax.set_yticks(y, labels if show_labels else [""] * len(y))
    ax.set_ylim(len(y) - 0.47, -0.55)
    return y


def dot(label, color, marker="o"):
    return Line2D([], [], color=color, marker=marker, linestyle="None", markersize=6, label=label)


def interval(ax, y, estimate, low, high, color, marker="o"):
    ax.hlines(y, low, high, color=color, linewidth=1.25, alpha=0.80, zorder=3)
    ax.scatter(estimate, y, s=26, color=color, marker=marker, edgecolor=PAPER, linewidth=0.5, zorder=4)


def coverage_plot(run_counts, dest):
    fig, axes = canvas(
        "Who is covered by the annotations?",
        "Scheduled and usable opening replies, by eventual branch outcome · First annotation run in each cohort",
        1, 2, (13, 5.9), left=0.165, top=0.76, bottom=0.19, wspace=0.48,
    )
    for ax, (cohort, name) in zip(axes.flat, COHORTS.items()):
        sample = run_counts.loc[(run_counts["cohort"] == cohort) & (run_counts["run_number"] == 1)]
        labels = [f"{model_name} · {outcome_name}" for model_name, _ in MODELS.values()
                  for outcome_name, _ in OUTCOMES.values()]
        y = show_rows(ax, labels)
        counts = []
        for model in MODELS:
            for outcome in OUTCOMES:
                cell = sample.loc[(sample["model_name"] == model) & (sample["delta_winning_branch"] == outcome)]
                counts.append((cell["replies"].sum(), cell.loc[cell["annotation_complete"], "replies"].sum()))
        scheduled, valid = np.array(counts).T
        for yy, number, available, color in zip(y, scheduled, valid, [item[1] for item in OUTCOMES.values()] * 2):
            ax.barh(yy, number, color="#DDE5EB", height=0.58)
            ax.barh(yy, available, color=color, height=0.58)
            ax.text(number + scheduled.max() * 0.025, yy, f"{available:,} / {number:,}",
                    color=INK, fontsize=9, va="center")
        ax.set_xlim(0, scheduled.max() * 1.37)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis_style(ax, name, "Opening replies")
    finish(fig, dest, "01_annotation_coverage",
           "Usable / scheduled appears at the end of each bar. Panels use different count scales.",
           [Patch(facecolor=color, label=label) for label, color in OUTCOMES.values()]
           + [Patch(facecolor="#DDE5EB", label="Unusable or missing")])


def prevalence_plot(results, dest, *, group, title, file, footnote):
    rows = results.loc[(results["group"] == group) & (results["metric"] == "presence")]
    shown = rows[["feature", "label"]].drop_duplicates()
    keys, labels = shown["feature"].tolist(), shown["label"].tolist()
    fig, axes = canvas(
        title, "Share of usable annotations containing each label · First run of each model",
        1, 2, (13, 6.0), left=0.125, top=0.78, bottom=0.18, wspace=0.26,
    )
    for col, (cohort, name) in enumerate(COHORTS.items()):
        ax = axes[0, col]
        y = show_rows(ax, labels, show_labels=col == 0)
        for model, (offset, marker) in zip(MODELS, ((-0.15, "o"), (0.15, "D"))):
            sample = rows.loc[(rows["cohort"] == cohort) & (rows["model_name"] == model)]
            sample = sample.set_index("feature").loc[keys]
            ax.hlines(y + offset, sample["comparison_mean"], sample["delta_mean"],
                      linewidth=1, color="#A3B0B9", zorder=2)
            for outcome, (label, color) in OUTCOMES.items():
                column = "delta_mean" if outcome else "comparison_mean"
                ax.scatter(sample[column], y + offset, marker=marker, color=color,
                           edgecolor=PAPER, linewidth=0.6, s=47, zorder=3)
        axis_style(ax, name, "Replies containing the label")
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    legend = [dot(label, color) for label, color in OUTCOMES.values()]
    legend.extend(dot(label, MUTED, marker) for (label, _), marker in zip(MODELS.values(), ("o", "D")))
    finish(fig, dest, file, footnote, legend)


EFFECT_KEYS = [
    "reply_components", "component_claim", "component_premise", "component_evidence",
    "component_conclusion", "component_question", "reply_edges", "reply_supports", "reply_attacks",
    "reply_concedes", "reply_qualifies", "reply_references", "reply_to_op", "reply_to_reply",
    "reply_explicit", "reply_inferred",
]

EFFECT_LABELS = {
    "reply_supports": "Reply supports", "reply_attacks": "Reply attacks",
    "reply_concedes": "Reply concedes", "reply_qualifies": "Reply qualifies",
    "reply_references": "Reply references",
}


def read_labels(rows, keys):
    labels = rows.drop_duplicates("feature").set_index("feature")["label"].to_dict()
    return [EFFECT_LABELS.get(key, labels[key]) for key in keys]


def symmetric_limit(rows, fields, minimum, step):
    available = rows[list(fields)].to_numpy(dtype=float)
    bound = np.max(np.abs(available[np.isfinite(available)]), initial=minimum)
    return np.ceil(bound / step) * step + 0.03 * step


def count_effect_plot(results, dest):
    rows = results.loc[(results["metric"] == "count") & (results["feature"].isin(EFFECT_KEYS))]
    labels = read_labels(rows, EFFECT_KEYS)
    limits = symmetric_limit(rows, ("standardized_ci_low", "standardized_ci_high"), 0.2, 0.1)
    fig, axes = canvas(
        "Which features differ by branch outcome?",
        "Standardized raw-count differences · Positive values indicate higher counts in delta-branch openings",
        1, 2, (13, 8.2), left=0.15, top=0.79, bottom=0.14, wspace=0.21,
    )
    for col, (cohort, name) in enumerate(COHORTS.items()):
        ax = axes[0, col]
        y = show_rows(ax, labels, show_labels=col == 0)
        for (model, (_, color)), offset in zip(MODELS.items(), (-0.15, 0.15)):
            sample = rows.loc[(rows["cohort"] == cohort) & (rows["model_name"] == model)]
            sample = sample.set_index("feature").loc[EFFECT_KEYS]
            interval(ax, y + offset, sample["standardized_difference"], sample["standardized_ci_low"],
                     sample["standardized_ci_high"], color)
        axis_style(ax, name, "Standardized mean difference", zero=True)
        ax.set_xlim(-limits, limits)
        ax.xaxis.set_major_locator(MaxNLocator(7, symmetric=True))
    finish(fig, dest, "04_diverging_effect_sizes",
           "Run 1 estimates with 95% intervals clustered by discussion. Means are scaled by the pooled within-group SD.",
           [dot(label, color) for label, color in MODELS.values()])


def cross_plot(cross, dest):
    keys = [key for key in EFFECT_KEYS if key not in {"reply_components", "reply_edges", "reply_to_reply"}]
    rows = cross.loc[(cross["metric"] == "presence") & (cross["feature"].isin(keys))]
    labels = read_labels(rows, keys)
    left_limits = symmetric_limit(rows, ("left_ci_low", "left_ci_high", "right_ci_low", "right_ci_high"), 10, 5)
    right_limits = symmetric_limit(rows, ("ci_low", "ci_high"), 10, 5)
    fig, axes = canvas(
        "Do the annotators see the same differences?",
        "Presence gaps on the replies with valid annotations from both models · First run of each model",
        2, 2, (13, 11.2), left=0.15, top=0.795, bottom=0.13, wspace=0.20, hspace=0.40,
    )
    for row, (cohort, name) in enumerate(COHORTS.items()):
        sample = rows.loc[rows["cohort"] == cohort].set_index("feature").loc[keys]
        first, second = axes[row]
        y = show_rows(first, labels)
        show_rows(second, labels, show_labels=False)
        first.hlines(y, sample["left_difference"], sample["right_difference"], color="#A9B4BB", linewidth=1.15)
        for side, (_, color), marker in zip(("left", "right"), MODELS.values(), ("o", "D")):
            first.scatter(sample[f"{side}_difference"], y, s=32, color=color, marker=marker,
                          zorder=3, edgecolor=PAPER, linewidth=0.45)
        interval(second, y, sample["difference"], sample["ci_low"], sample["ci_high"], "#3C5265")
        n = sample["shared_valid_graphs"].iloc[0]
        axis_style(first, f"{name} · {n:,} shared replies", "Delta − comparison (percentage points)", zero=True)
        axis_style(second, "Difference between models", "Gemini gap − GPT gap (percentage points)", zero=True)
        first.set_xlim(-left_limits, left_limits)
        second.set_xlim(-right_limits, right_limits)
        for ax in (first, second):
            ax.xaxis.set_major_locator(MaxNLocator(7, symmetric=True))
    finish(fig, dest, "05_cross_annotator_effects",
           "Right panels show 95% intervals for the paired difference in prevalence gaps, clustered by discussion.",
           [dot(label, color, marker) for (label, color), marker in zip(MODELS.values(), ("o", "D"))]
           + [dot("Paired model difference", "#3C5265")])


def normalization_plot(results, dest):
    keys = [key for key in EFFECT_KEYS if key not in {"reply_to_reply", "reply_explicit", "reply_inferred"}]
    rows = results.loc[results["feature"].isin(keys) & results["metric"].isin(["count", "rate"])]
    labels = read_labels(rows, keys)
    limits = symmetric_limit(rows, ("standardized_ci_low", "standardized_ci_high"), 0.2, 0.1)
    fig, axes = canvas(
        "How do the gaps change per 100 reply words?",
        "Standardized group differences for raw counts and counts per 100 reply words · Run 1",
        2, 2, (13, 11.2), left=0.15, top=0.795, bottom=0.13, wspace=0.22, hspace=0.39,
    )
    for row, (cohort, name) in enumerate(COHORTS.items()):
        for col, (model, (model_name, model_color)) in enumerate(MODELS.items()):
            ax = axes[row, col]
            y = show_rows(ax, labels, show_labels=col == 0)
            for (metric, color), offset in zip(COMPARISON_COLORS.items(), (-0.15, 0.15)):
                sample = rows.loc[(rows["cohort"] == cohort) & (rows["model_name"] == model)
                                  & (rows["metric"] == metric)].set_index("feature").loc[keys]
                interval(ax, y + offset, sample["standardized_difference"], sample["standardized_ci_low"],
                         sample["standardized_ci_high"], color, marker="o" if metric == "count" else "D")
            axis_style(ax, f"{name} · {model_name}", "Standardized mean difference", zero=True,
                       title_color=model_color)
            ax.set_xlim(-limits, limits)
            ax.xaxis.set_major_locator(MaxNLocator(7, symmetric=True))
    finish(fig, dest, "06_raw_vs_normalized",
           "Positive values indicate higher values in delta-branch openings. Intervals are 95% and clustered by discussion.",
           [dot("Raw count", COMPARISON_COLORS["count"]),
            dot("Per 100 reply words", COMPARISON_COLORS["rate"], "D")])


def render(output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "text.color": INK,
    })
    tables = output / "tables"
    dest = output / "figures"
    dest.mkdir(exist_ok=True)
    results = pd.read_csv(tables / "feature_comparisons.csv").query("run_number == 1 and cohort != 'pilot'")
    cross = pd.read_csv(tables / "cross_annotator_comparisons.csv").query(
        "run_left == 1 and run_right == 1 and cohort != 'pilot'"
    )
    coverage_plot(pd.read_csv(tables / "run_coverage.csv"), dest)
    prevalence_plot(results, dest, group="Component", title="What argumentative roles appear in replies?",
                    file="02_component_prevalence",
                    footnote="A component can carry multiple roles. The denominator is all usable openings in each group.")
    prevalence_plot(results, dest, group="Reply relationship", title="How do replies connect arguments?",
                    file="03_relationship_prevalence",
                    footnote="Reply-origin edges can target the opening reply or the OP. Both explicit and inferred edges are included.")
    count_effect_plot(results, dest)
    cross_plot(cross, dest)
    normalization_plot(results, dest)
