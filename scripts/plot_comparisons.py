"""Replot the 15 paper comparisons from supplied or recomputed measurements."""
import argparse
import json
import math
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/reduced-cfk-paper-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterSciNotation, LogLocator, MaxNLocator
from _common import HERE, METHODS, read_rows
KINDS = {"sphere": "sphere", "plane": "hyperplane", "cube": "hypercube"}
METRICS = ("facets", "minimum", "mean", "max_crossed_edge_length")
LABELS = ("Number of facets\n(log scale)", "Minimum RMS fatness\n(log scale)",
          "Mean RMS fatness\n(log scale)", "Maximal length of crossed edges\n(log scale)")
def proof(record, method):
    return record["proof"]

def measurement(record, metric):
    return record["quality"][metric] if metric in ("minimum", "mean") else record[metric]


def decimal_tick(value, _position=None):
    # In particular, 0.8 rather than 8 x 10^-1, including minor log ticks.
    return f"{value:.12f}".rstrip("0").rstrip(".") if value else "0"


def include_upper_tick(ax, metric, high):
    """Keep a labeled tick above the data, with a little room for markers."""
    bottom, _ = ax.get_ylim()
    if metric == "facets":
        upper = 10. ** math.ceil(math.log10(high))
    else:
        # A nearby round number avoids adding a whole logarithmic decade.
        upper = MaxNLocator(nbins=5).tick_values(0, high * 1.01)[-1]
        if metric in ("mean", "max_crossed_edge_length") and isinstance(ax.yaxis.get_major_locator(), FixedLocator):
            # Preserve the existing decimal spacing for a narrow value range.
            above = [t for t in ax.get_yticks() if t > high * (1 + 1e-12)]
            if above:
                upper = min(above)
    ax.set_ylim(bottom, upper * (upper / bottom) ** .02)
    ticks = [t for t in ax.get_yticks() if bottom <= t < upper
             and not math.isclose(t, upper, rel_tol=1e-9)]
    ax.yaxis.set_major_locator(FixedLocator([*ticks, upper]))
    if metric in ("mean", "max_crossed_edge_length"):
        # A new upper label can collide with an automatically placed minor
        # label (for example 1.25 beside 1.2). Keep the upper label and omit
        # only minor ticks too close to a labeled major tick on the page.
        major_y = [ax.transData.transform((0, t))[1] for t in ax.get_yticks()]
        gap = 1.35 * plt.rcParams["ytick.labelsize"] * ax.figure.dpi / 72
        minor = [t for t in ax.yaxis.get_minorticklocs() if t > 0
                 and all(abs(ax.transData.transform((0, t))[1] - y) >= gap for y in major_y)]
        ax.yaxis.set_minor_locator(FixedLocator(minor))
    if metric in ("facets", "minimum"):
        # Non-decade upper ticks must also be labeled on the log axis.
        scientific = LogFormatterSciNotation(
            base=10, labelOnlyBase=False, minor_thresholds=(math.inf, math.inf))
        if metric == "minimum":
            # A compact top label keeps the neighboring panel's space clear.
            scientific.set_axis(ax.yaxis)
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda value, position: decimal_tick(value) if math.isclose(value, upper, rel_tol=1e-9)
                and not math.isclose(math.log10(value), round(math.log10(value)), abs_tol=1e-9)
                else scientific(value, position)))
        else:
            ax.yaxis.set_major_formatter(scientific)


def draw_figure(case, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelsize": 14, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
        fig.subplots_adjust(left=.085, right=.99, bottom=.17, top=.83, wspace=.40)
        k_values = list(range(case["last_common"] + 1))
        for ax, metric, label in zip(axes, METRICS, LABELS):
            values = []
            for method in ("grande", "reduced"):
                records = case[method]["records"][:len(k_values)]
                yy = [measurement(row, metric) for row in records]
                values.extend(yy)
                if method == "grande":
                    ax.plot(k_values, yy, color="#D55E00", linestyle="-",
                            marker="^", markersize=5.5, linewidth=1.9)
                else:
                    ax.plot(k_values, yy, color="#0072B2", linestyle="-", linewidth=1.9)
                    for is_filled in (False, True):
                        selected = [k for k, row in enumerate(records)
                                    if (row["level"] == 0 or proof(row, "reduced") == "P") == is_filled]
                        ax.plot(selected, [yy[k] for k in selected], color="#0072B2",
                                linestyle="None", marker="o", markersize=5.5,
                                markerfacecolor="#0072B2" if is_filled else "white",
                                markeredgewidth=1.3, zorder=4)
            ax.set_yscale("log")
            low, high = min(values), max(values)
            if math.isclose(low, high, rel_tol=1e-9):
                ax.set_ylim(low / 1.08, high * 1.08)
                ax.yaxis.set_major_locator(FixedLocator([low]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.6g}"))
                ax.yaxis.set_minor_locator(FixedLocator([]))
            elif metric in ("mean", "max_crossed_edge_length"):
                if high / low < 2.5:
                    # Closely spaced decimal ticks on the logarithmic axis.
                    ticks = MaxNLocator(nbins=4).tick_values(low, high)
                    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if t > 0]))
                    ax.yaxis.set_minor_locator(FixedLocator([]))
                else:
                    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
                    if high / low < 100:
                        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=12))
                        ax.yaxis.set_minor_formatter(FuncFormatter(decimal_tick))
                    else:
                        ax.yaxis.set_minor_locator(FixedLocator([]))
                ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
            include_upper_tick(ax, metric, high)
            ax.set_ylabel(label)
            ax.set_xlabel("Refinement iteration")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.set_xlim(-.04 * max(1, case["last_common"]), 1.04 * max(1, case["last_common"]))
            ax.grid(axis="y", which="major", color="0.90", linewidth=.6)
            ax.grid(axis="x", which="major", color="0.94", linewidth=.6)
        fig.suptitle(f"Adaptive refinement of a {KINDS[case['kind']]} in {case['dimension']}D",
                     fontsize=20, x=.5, y=.905, ha="center", va="center")
        handles = [
            Line2D([], [], color="#0072B2", marker="o", markerfacecolor="#0072B2",
                   label="Reduced CFK", linewidth=1.9),
            Line2D([], [], color="#D55E00", marker="^", label="Grande red-green", linewidth=1.9),
        ]
        fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.995, .905),
                   frameon=False, fontsize=14, ncol=2, handlelength=2.0,
                   columnspacing=1.1, handletextpad=.6)
        # Center on the cropped output, whose left/right text extents can differ.
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        fig._suptitle.set_x((bounds.x0 + bounds.x1) / (2 * fig.get_figwidth()))
        fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=.04,
                    metadata={"Creator": "reduced_cfk paper figure exporter",
                    "CreationDate": None, "ModDate": None})
        preview = output.parent.parent / 'previews' / output.with_suffix('.png').name
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=150, bbox_inches="tight", pad_inches=.04)
        plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE, help='Bundle or recomputation root')
    parser.add_argument('--output', type=Path, help='Figure root (default: DATA/figures)')
    args = parser.parse_args()
    output = (args.output or args.data / 'figures') / 'comparisons'
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.data)
    count = 0
    for d, dataset in sorted({(r['dimension'], r['dataset']) for r in rows}):
        case = {'dimension': d, 'kind': {'hyperplane':'plane','hypercube':'cube'}.get(dataset,dataset)}
        for method, name in METHODS.items():
            selected = sorted((r for r in rows if r['dimension']==d and r['dataset']==dataset and r['method']==name), key=lambda r:r['iteration'])
            case[method] = {'records': [dict(r, level=r['iteration'], quality={'minimum':r['minimum'], 'mean':r['mean']}) for r in selected]}
        if any(not case[m]['records'] for m in METHODS):
            continue
        last = min(case[m]['records'][-1]['iteration'] for m in METHODS)
        if last == 0:
            continue
        for m in METHODS:
            if [r['iteration'] for r in case[m]['records'][:last+1]] != list(range(last+1)):
                raise ValueError(f'Non-contiguous trajectory: {d} {dataset} {m}')
        case['last_common'] = last
        path = output / f'd{d}_{dataset}_crossed_edges.pdf'
        draw_figure(case, path)
        print(path)
        count += 1
    if not count:
        raise SystemExit('No comparison has both methods with at least one completed refinement')


if __name__ == '__main__':
    main()
