"""Regenerate the report figures and the complete split-averaged diagnostic atlas."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from .config import FEES, FN, METHODS, MODELS, OUT, SIZES

FIG = OUT / "figures"
NAVY, TEAL, ORANGE, VIOLET = "#183854", "#007669", "#ba4d23", "#7755a6"
GREY, PALE = "#52667a", "#d9e3eb"
C = dict(zip(METHODS, [NAVY, ORANGE, TEAL]))
MC = dict(zip(MODELS, [TEAL, VIOLET, ORANGE, NAVY]))
MARK = dict(zip(METHODS, ["o", "s", "^"]))
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.edgecolor": PALE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "axes.axisbelow": True,
        "grid.color": PALE,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.45,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)


def save(fig, name):
    fig.savefig(
        FIG / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def prep():
    b = pd.read_csv(OUT / "bins.csv.gz")
    b["total_p"] = b["predicted"].fillna(0) * b["count"]
    keys = ["dataset", "model", "n", "method"]
    freq = b.groupby(keys + ["scheme", "bin"], as_index=False)[
        ["count", "positives", "total_p"]
    ].sum()
    freq["pred"] = freq.total_p / freq["count"].replace(0, np.nan)
    freq["obs"] = freq.positives / freq["count"].replace(0, np.nan)
    m = pd.read_csv(OUT / "murphy.csv.gz")
    curves = m.groupby(keys + ["threshold"], as_index=False).loss.mean()
    return freq, curves


def reliability(ax, table, full=True):
    bound = 1 if full else 0.80
    ax.plot([0, bound], [0, bound], color="#8c9da7", ls="--", lw=0.9)
    for name in METHODS:
        t = table[(table.method == name) & (table["count"] > 0)]
        ax.plot(
            t.pred,
            t.obs,
            color=C[name],
            label=name,
            marker=MARK[name],
            ms=3.5,
            alpha=0.88,
            mec="white",
            mew=0.35,
        )
    ax.set(
        xlim=(-0.015, bound + 0.015),
        ylim=(-0.02, bound + 0.03),
        xlabel="Mean forecast",
        ylabel="Observed fraction",
    )
    if table.dataset.iloc[0] == "fraud" and table.scheme.iloc[0] == "quantile":
        # The highest equal-frequency bin still averages only a few percent.
        for axis in (ax.set_xscale, ax.set_yscale):
            axis("symlog", linthresh=0.0001, linscale=0.65)
        ax.set(xlim=(-0.00001, 1.08), ylim=(-0.00001, 1.08))
        for axis in (ax.set_xticks, ax.set_yticks):
            axis([0, 0.0001, 0.001, 0.01, 0.1, 1], ["0", ".0001", ".001", ".01", ".1", "1"])
        ax.minorticks_off()
        ax.set_xlabel("Mean forecast  (log above 0.0001)")
        ax.tick_params(labelsize=7.1)
    ax.grid()


def murphy(ax, table):
    for cost in FN:
        ax.axvline(1 / (1 + cost), color="#a4b3c0", lw=0.8, ls=":")
    for name in METHODS:
        t = table[table.method == name]
        ax.plot(
            t.threshold,
            t.loss * 1000,
            color=C[name],
            label=name,
            ls={"Raw": "-", "Platt": "--", "Iso": "-."}[name],
        )
    ax.set(
        xscale="log",
        xlim=(0.0001, 1),
        ylim=(0, None),
        xlabel="Threshold c  (log scale)",
        ylabel="Elementary loss × 1,000",
    )
    ax.set_xticks(
        [0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1],
        ["0.01%", "0.1%", "1%", "5%", "10%", "20%", "50%", "100%"],
    )
    ax.minorticks_off()
    ax.grid(axis="y")


def report_panels(freq, curves):
    probs = pd.read_csv(OUT / "summary/probabilities.csv")
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.1, 1.92), gridspec_kw={"wspace": 0.36})
    reliability(
        l,
        freq.query("dataset=='default' and n==5000 and model=='LR' and scheme=='quantile'"),
        full=False,
    )
    l.set_title("Default  /  LR reliability")
    l.legend(loc="upper left", handlelength=1.35, borderpad=0.1, labelspacing=0.24)
    for method in METHODS:
        sub = probs.query("model=='LR' and dataset=='fraud' and method==@method")
        r.plot(
            range(3),
            1000 * sub.logloss_mean,
            marker=MARK[method],
            ms=4,
            color=C[method],
            label=method,
        )
    r.set_xticks(range(3), ["9", "35", "104"])
    r.set(xlabel="Post-hoc positives", ylabel="Log loss × 1,000", ylim=(3.45, 8.75))
    r.grid(axis="y")
    r.set_title("Fraud  /  LR by label budget")
    r.legend(loc="upper right", labelspacing=0.24, handlelength=1.35, borderpad=0.1)
    save(fig, "probability")

    curves_lr = curves.query("dataset=='fraud' and model=='LR' and n==60000")
    fig, (l, r) = plt.subplots(
        1, 2, figsize=(7.1, 1.91), gridspec_kw={"wspace": 0.35, "width_ratios": [1.25, 1]}
    )
    murphy(l, curves_lr)
    l.set_title("Fraud  /  LR Murphy curves")
    l.legend(loc="upper left", handlelength=1.5, borderpad=0.1, labelspacing=0.2)
    l.set_xticks([0.0001, 0.001, 0.01, 0.05, 0.2, 1], [".01%", ".1%", "1%", "5%", "20%", "100%"])
    pivot = curves_lr.pivot(index="threshold", columns="method", values="loss")
    small = pivot.loc[0.002:0.035]
    gap = (small.Iso - small.Raw) * 1000
    r.axhline(0, color=NAVY, lw=0.7)
    r.axvline(0.01, color=GREY, ls=":", lw=1)
    r.plot(small.index, gap, color=TEAL)
    r.fill_between(
        small.index, gap.to_numpy(), 0, where=gap.to_numpy() > 0, color=ORANGE, alpha=0.19
    )
    r.fill_between(small.index, gap.to_numpy(), 0, where=gap.to_numpy() < 0, color=TEAL, alpha=0.12)
    r.scatter([0.01], [gap.loc[0.01]], s=21, color=ORANGE, zorder=5)
    r.set_title("Local difference  /  Iso − raw")
    r.set(xlabel="Threshold c", ylabel="Loss difference × 1,000")
    r.set_xticks([0.005, 0.01, 0.02, 0.03], ["0.5%", "1%", "2%", "3%"])
    r.grid(axis="y")
    save(fig, "murphy")

    h2 = pd.read_csv(OUT / "h2_points.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 1.95), sharey=True, gridspec_kw={"wspace": 0.11})
    for ax, fee in zip(axes, FEES):
        z = h2[h2.cost == fee]
        rho = z.distance.corr(z.saving, method="spearman")
        ax.set_title(f"Fee {fee}    ρ = {rho:+.2f}", fontsize=9.5)
        ax.axhline(0, lw=0.85, color=NAVY)
        for model in MODELS:
            for n, marker in zip(SIZES["fraud"], ["o", "^", "s"]):
                t = z[(z.model == model) & (z.n == n)]
                ax.scatter(
                    t.distance,
                    t.saving * 1000,
                    color=MC[model],
                    marker=marker,
                    s=15,
                    alpha=0.73,
                    edgecolors="white",
                    linewidths=0.27,
                )
        ax.set(xlim=(-0.09, 2.46), ylim=(-73, 146), xticks=[0, 1, 2], yticks=[-50, 0, 50, 100])
        ax.grid(axis="y")
    axes[0].set_ylabel("D+ − Platt per 1,000")
    axes[1].set_xlabel("Absolute log slope  |ln a|")
    handles = [Line2D([], [], color=MC[m], lw=3, label=m) for m in MODELS]
    handles += [
        Line2D(
            [],
            [],
            ls="",
            color=GREY,
            marker=m,
            ms=4.5,
            label=f"{n} positive" + ("s" if n != 1 else ""),
        )
        for n, m in zip([9, 35, 104], ["o", "^", "s"])
    ]
    fig.legend(
        handles=handles,
        ncol=7,
        loc="lower center",
        bbox_to_anchor=(0.51, -0.39),
        columnspacing=0.94,
        handlelength=1.1,
        handletextpad=0.45,
    )
    save(fig, "h2")

    h3 = pd.read_csv(OUT / "summary/h3.csv")
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), layout="constrained")
    for row, name in enumerate(SIZES):
        for j, cost in enumerate(FN):
            ax = axes[row, j]
            ax.axhline(0, color=GREY, ls="--", lw=0.9)
            for i, model in enumerate(MODELS):
                sub = h3.query("dataset==@name and model==@model and cost==@cost")
                ax.errorbar(
                    np.arange(3) + 0.055 * (i - 1.5),
                    1000 * sub["mean"],
                    yerr=1000 * sub["std"],
                    color=MC[model],
                    marker="o",
                    ms=4,
                    capsize=2,
                    lw=1.1,
                    label=model,
                )
            ax.set_xticks(range(3), sub.post_pos)
            ax.set_title(f"{name.title()}  /  1 to {cost}")
            ax.grid(axis="y")
            if j == 0:
                ax.set_ylabel("Tuned − Platt per 1,000")
            if row:
                ax.set_xlabel("Post-hoc positives")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.996, 1.01),
        ncol=4,
        fontsize=8,
        columnspacing=0.8,
        handlelength=1.5,
    )
    fig.suptitle(
        "Fixed costs    /    Paired mean ± one split SD. Positive values favour Platt.",
        x=0.04,
        ha="left",
        fontsize=13,
    )
    save(fig, "h3")


def atlas(freq, curves):
    # Counts refer to test appearances across overlapping splits, not unique rows.
    with PdfPages(FIG / "diagnostics.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        page = 0
        for name, sizes in SIZES.items():
            for n in sizes:
                for model in MODELS:
                    page += 1
                    f = plt.figure(figsize=(8.27, 11.69))
                    f.text(
                        0.08,
                        0.947,
                        f"CALIBRATION  /  DIAGNOSTICS                                         {page:02d}   OF   24",
                        color=TEAL,
                        fontsize=11,
                        weight="bold",
                    )
                    f.text(
                        0.08,
                        0.905,
                        f"{name.title()}    /    {model}    /    {n:,} post-hoc labels",
                        fontsize=18,
                        weight="bold",
                    )
                    f.text(
                        0.08,
                        0.88,
                        "Each forecast is evaluated on held-out data. Dashed diagonals indicate perfect calibration.",
                        color=GREY,
                        fontsize=9,
                    )
                    z = freq.query("dataset==@name and n==@n and model==@model")
                    for i, (scheme, title) in enumerate(
                        [("width", "Equal width"), ("quantile", "Equal frequency")]
                    ):
                        left = 0.102 + 0.465 * i
                        ax = f.add_axes([left, 0.631, 0.355, 0.195])
                        sub = z[z.scheme == scheme]
                        reliability(ax, sub)
                        ax.set_title(title + "  /  15 bins", pad=9)
                        if name == "fraud" and scheme == "quantile":
                            ax.legend(
                                loc="lower right",
                                handlelength=1.4,
                                borderpad=0.15,
                                labelspacing=0.25,
                            )
                        else:
                            ax.legend(
                                loc="upper left", handlelength=1.5, borderpad=0.15, labelspacing=0.3
                            )
                        box = f.add_axes([left - 0.025, 0.328, 0.405, 0.235])
                        box.axis("off")
                        cells = []
                        for b in range(1, 16):
                            row = [str(b)]
                            for method in METHODS:
                                r = sub[(sub.bin == b) & (sub.method == method)].iloc[0]
                                row.append(
                                    f"{int(r['count']):,} / {int(r.positives):,}"
                                    if r["count"]
                                    else "–"
                                )
                            cells.append(row)
                        table = box.table(
                            cellText=cells,
                            colLabels=["Bin", *METHODS],
                            cellLoc="right",
                            colLoc="right",
                            colWidths=[0.1, 0.3, 0.3, 0.3],
                            bbox=[0, 0, 1, 1],
                        )
                        table.auto_set_font_size(False)
                        table.set_fontsize(7.7)
                        for (r, c), cell in table.get_celld().items():
                            cell.set_edgecolor("white")
                            cell.set_facecolor(NAVY if not r else ("#eaf1f5" if r % 2 else "white"))
                            cell.get_text().set_color("white" if not r else NAVY)
                    f.text(
                        0.077,
                        0.302,
                        "Cells give total rows / positives across ten test splits. A row can recur in other splits.",
                        fontsize=8.6,
                        color=GREY,
                    )
                    f.text(
                        0.077,
                        0.284,
                        "Points pool test appearances by bin number. Tied scores stay together. Empty bins are omitted.",
                        fontsize=8.6,
                        color=GREY,
                    )
                    ax = f.add_axes([0.102, 0.098, 0.82, 0.133])
                    murphy(ax, curves.query("dataset==@name and n==@n and model==@model"))
                    ax.set_title("Murphy diagram  /  mean across ten splits", pad=8)
                    ax.legend(
                        loc="upper left",
                        bbox_to_anchor=(0.60, 1.24),
                        ncol=3,
                        handlelength=1.6,
                        columnspacing=1.1,
                    )
                    f.text(
                        0.077,
                        0.032,
                        "Dotted lines mark the five decision thresholds. The horizontal axis starts at 0.01%.",
                        fontsize=8.5,
                        color=GREY,
                    )
                    pdf.savefig(f)
                    plt.close(f)


def trends():
    table = pd.read_csv(OUT / "summary/probabilities.csv")
    with PdfPages(FIG / "budgets.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for name in SIZES:
            for metric, label in [
                ("brier", "Brier"),
                ("logloss", "Log loss"),
                ("auc", "ROC AUC"),
                ("ece_width", "Equal-width ECE"),
                ("ece_quantile", "Equal-frequency ECE"),
            ]:
                fig, axs = plt.subplots(2, 2, figsize=(9, 6.3))
                fig.subplots_adjust(
                    hspace=0.46, wspace=0.26, top=0.83, left=0.10, right=0.95, bottom=0.12
                )
                for ax, model in zip(axs.ravel(), MODELS):
                    for i, method in enumerate(METHODS):
                        t = table.query("dataset==@name and model==@model and method==@method")
                        ax.errorbar(
                            np.arange(3) + 0.04 * (i - 1),
                            t[metric + "_mean"],
                            yerr=t[metric + "_std"],
                            marker=MARK[method],
                            ms=4,
                            color=C[method],
                            label=method,
                            capsize=2,
                        )
                    ax.set_xticks(range(3), t.post_pos)
                    ax.set_title(model)
                    ax.grid(axis="y")
                    ax.tick_params(labelsize=8)
                    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                fig.suptitle(
                    f"{name.title()}   /   {label}",
                    x=0.10,
                    y=0.955,
                    ha="left",
                    weight="bold",
                    fontsize=15,
                )
                fig.text(0.10, 0.893, "Mean ± one split SD. Scales vary by model.", color=GREY)
                fig.legend(
                    *axs[0, 0].get_legend_handles_labels(),
                    loc="upper right",
                    bbox_to_anchor=(0.96, 0.955),
                    ncol=3,
                )
                fig.supxlabel("Post-hoc positives", fontsize=10, y=0.038)
                pdf.savefig(fig)
                plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    freq, curves = prep()
    report_panels(freq, curves)
    atlas(freq, curves)
    trends()


if __name__ == "__main__":
    main()
