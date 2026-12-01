#!/usr/bin/env python3
"""Plots network traffic and processing-time latency of the TEAM baseline against partitioned inference.

Reads the CSV of team-bench.sh (one or more files, one cluster configuration per --label). Repetition 0 is the warm-up
run and is left out unless --keep-warmup is given. Writes two figures:

    <prefix>-network.png   data- and control-plane bytes per station (mean, whiskers: smallest and largest run)
    <prefix>-latency.png   total latency of every run, and the median latency per stage

    python plot_team_bench.py team-bench.csv --label COMPILER-4 -o team-bench-compiler-4

Besides the figures, it prints the values as a table.
"""

import argparse
import csv
import logging
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

# The same tokens as plot_station_traffic.py: categorical slots 1 and 2 of the reference palette.
THEMES = {
    "light": {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7", "default": "#2a78d6", "partitioned": "#eb6834"},
    "dark": {"surface": "#1a1a19", "primary": "#f0efec", "secondary": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835", "default": "#3987e5", "partitioned": "#d95926"},
}
SETUPS = ("default", "partitioned")
NAMES = {"default": "baseline", "partitioned": "partitioned"}
STATIONS = 4


def read_rows(paths, label, keep_warmup):
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as file:
            rows += list(csv.DictReader(file))
    labels = sorted({row["label"] for row in rows})
    if label is None:
        if len(labels) != 1:
            sys.exit(f"the files hold several configurations ({', '.join(labels)}); choose one with --label")
        label = labels[0]
    rows = [row for row in rows if row["label"] == label and (keep_warmup or int(row["rep"]) > 0)]
    if not rows:
        sys.exit(f"no measured runs for {label}")
    return label, rows


def values(rows, setup, column):
    return [int(row[column]) for row in rows if row["setup"] == setup and row[column] != ""]


def stages(rows, setup):
    """Returns [(stage name, durations in ms)] of the setup's runs."""
    runs = [row for row in rows if row["setup"] == setup and row["latency_ms"] != ""]
    if setup == "default":
        # The sink-side CLOCK() of the baseline is evaluated together with the ingestion CLOCK() (both stamps are
        # equal in every run), so its latency cannot be split.
        return [("ingest → output (stages not separable)", [int(r["output_ts"]) - int(r["last_ingest_ts"]) for r in runs])]
    return [("station\nwindow + encoder", [int(r["station_done_ts"]) - int(r["last_ingest_ts"]) for r in runs]),
            ("transfer", [int(r["sink_arrival_ts"]) - int(r["station_done_ts"]) for r in runs]),
            ("sink\nwindow + head", [int(r["output_ts"]) - int(r["sink_arrival_ts"]) for r in runs])]


def kilobytes(value, _position=None):
    return f"{value / 1000:,.0f}"


def style_axis(axis, theme, value_axis="y"):
    axis.set_facecolor(theme["surface"])
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom" if value_axis == "y" else "left"].set_visible(True)
    axis.spines["bottom" if value_axis == "y" else "left"].set_color(theme["axis"])
    axis.tick_params(axis="both", colors=theme["muted"], length=0, labelsize=9)
    category_axis = "x" if value_axis == "y" else "y"
    axis.tick_params(axis=category_axis, labelcolor=theme["secondary"], labelsize=10, pad=6)
    getattr(axis, f"{value_axis}axis").set_major_locator(MaxNLocator(nbins=5))
    axis.grid(axis=value_axis, color=theme["grid"], linewidth=1, zorder=0)
    axis.set_axisbelow(True)


def finish(figure, theme, title, output):
    handles = [plt.Rectangle((0, 0), 1, 1, color=theme[setup]) for setup in SETUPS]
    figure.text(0.012, 0.955, title, ha="left", va="bottom", fontsize=10, color=theme["secondary"])
    figure.legend(handles, [NAMES[setup] for setup in SETUPS], loc="upper left", bbox_to_anchor=(0.012, 0.945),
                  ncol=2, frameon=False, fontsize=9, labelcolor=theme["secondary"], handlelength=1, handleheight=1)
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(output, dpi=200, facecolor=theme["surface"])
    plt.close(figure)


def plot_network(rows, theme, title, output):
    planes = (("data plane", "data_tx_stations"), ("control plane", "control_tx_stations"))
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    figure.patch.set_facecolor(theme["surface"])
    gap, width = 0.04, 0.28
    offset = (width + gap) / 2
    for axis, (plane, column) in zip(axes, planes):
        means = {}
        for position, setup in zip((-offset, offset), SETUPS):
            per_station = [value / STATIONS for value in values(rows, setup, column)]
            mean, low, high = statistics.mean(per_station), min(per_station), max(per_station)
            means[setup] = mean
            axis.bar([position], [mean], width=width, color=theme[setup], zorder=2)
            if low != high:
                axis.errorbar([position], [mean], yerr=[[mean - low], [high - mean]], fmt="none",
                              ecolor=theme["secondary"], elinewidth=1, capsize=3, zorder=3)
            axis.annotate(f"{mean / 1000:.1f} KB", (position, high), xytext=(0, 4), textcoords="offset points",
                          ha="center", va="bottom", fontsize=9, color=theme["secondary"])
        change = means["partitioned"] / means["default"] - 1
        axis.set_title(f"{plane.capitalize()}: {change:+.1%}".replace("-", "−"), loc="left", color=theme["primary"],
                       fontsize=10, fontweight="semibold")
        axis.set_xticks([0], ["per station"])
        axis.set_xlim(-0.74, 0.74)
        style_axis(axis, theme)
        axis.yaxis.set_major_formatter(FuncFormatter(kilobytes))
        axis.set_ylabel("sent bytes per station [KB]", color=theme["secondary"], fontsize=9)
        axis.set_ylim(0, axis.get_ylim()[1] * 1.12)
    finish(figure, theme, title, output)


def plot_latency(rows, theme, title, output):
    figure, (runs_axis, stage_axis) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1, 1.9]})
    figure.patch.set_facecolor(theme["surface"])

    # Every run as a dot, the median as a short line; with few runs a box would claim a distribution that isn't there.
    for center, setup in enumerate(SETUPS):
        latencies = values(rows, setup, "latency_ms")  # in run order, so the spread does not suggest a trend
        spread = 0.16
        xs = [center + spread * (i / max(len(latencies) - 1, 1) - 0.5) for i in range(len(latencies))]
        runs_axis.scatter(xs, latencies, s=36, color=theme[setup], edgecolors=theme["surface"], linewidths=2,
                          zorder=3)
        median = statistics.median(latencies)
        runs_axis.hlines(median, center - 0.2, center + 0.2, color=theme["primary"], linewidth=2, zorder=4)
        runs_axis.annotate(f"{median:.0f} ms", (center + 0.2, median), xytext=(5, 0), textcoords="offset points",
                           ha="left", va="center", fontsize=9, color=theme["secondary"])
    runs_axis.set_xticks(range(len(SETUPS)), [NAMES[setup] for setup in SETUPS])
    runs_axis.set_xlim(-0.55, len(SETUPS) - 0.3)
    style_axis(runs_axis, theme)
    runs_axis.set_ylim(0, runs_axis.get_ylim()[1] * 1.1)
    runs_axis.set_ylabel("latency [ms]", color=theme["secondary"], fontsize=9)
    count = len(values(rows, "default", "latency_ms"))
    runs_axis.set_title(f"Every run (n = {count})", loc="left", color=theme["primary"], fontsize=10,
                        fontweight="semibold")

    # One row per setup: the median of every stage, laid end to end from the last ingested sample.
    height = 0.42
    for row, setup in enumerate(SETUPS):
        start = 0.0
        for name, durations in stages(rows, setup):
            duration = statistics.median(durations)
            # The 2 px surface gap between touching segments, drawn as a thin surface-coloured edge.
            stage_axis.barh([row], [duration], left=start, height=height, color=theme[setup],
                            edgecolor=theme["surface"], linewidth=2, zorder=2)
            # Above the bar (the axis is inverted, so its top edge is row - height / 2): text on the fill is hard to
            # read, and a short stage is narrower than its label.
            stage_axis.annotate(f"{name}\n{duration:.0f} ms", (start + duration / 2, row - height / 2),
                                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                                color=theme["secondary"], linespacing=1.15,
                                bbox={"boxstyle": "square,pad=0.15", "facecolor": theme["surface"], "edgecolor": "none"})
            start += duration
    stage_axis.set_yticks(range(len(SETUPS)), [NAMES[setup] for setup in SETUPS])
    stage_axis.set_ylim(-0.5, len(SETUPS) - 0.05)
    stage_axis.invert_yaxis()
    style_axis(stage_axis, theme, value_axis="x")
    stage_axis.set_xlim(0, stage_axis.get_xlim()[1] * 1.05)
    stage_axis.set_xlabel("ms after the last sample was ingested (median per stage)", color=theme["secondary"],
                          fontsize=9)
    stage_axis.set_title("Where the time goes", loc="left", color=theme["primary"], fontsize=10,
                         fontweight="semibold")
    finish(figure, theme, title, output)


def print_table(rows):
    print(f"{'':<34} {'baseline':>10} {'partitioned':>12}")
    for name, column, scale in (("data plane per station [B]", "data_tx_stations", STATIONS),
                                ("control plane per station [B]", "control_tx_stations", STATIONS)):
        print(f"{name:<34} " + " ".join(f"{statistics.mean(values(rows, s, column)) / scale:>{w},.0f}"
                                        for s, w in zip(SETUPS, (10, 12))))
    print(f"{'latency, median [ms]':<34} " + " ".join(f"{statistics.median(values(rows, s, 'latency_ms')):>{w}.0f}"
                                                     for s, w in zip(SETUPS, (10, 12))))
    for setup in SETUPS:
        for name, durations in stages(rows, setup):
            label = f"  {NAMES[setup]}: {name.replace(chr(10), ' ').replace('→', '->')}"
            print(f"{label:<34} {statistics.median(durations):>10.0f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", help="team-bench.sh output(s)")
    parser.add_argument("--label", help="cluster configuration to plot, e.g. COMPILER-4 (needed if there are several)")
    parser.add_argument("-o", "--output", default="team-bench", help="file prefix; writes <prefix>-network.png and "
                                                                     "<prefix>-latency.png")
    parser.add_argument("--format", default="png", help="figure format (png, pdf, svg)")
    parser.add_argument("--keep-warmup", action="store_true", help="also use repetition 0")
    parser.add_argument("--dark", action="store_true", help="dark background, e.g. for slides")
    args = parser.parse_args()

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]
    label, rows = read_rows(args.csv, args.label, args.keep_warmup)
    theme = THEMES["dark" if args.dark else "light"]
    print_table(rows)
    network, latency = Path(f"{args.output}-network.{args.format}"), Path(f"{args.output}-latency.{args.format}")
    plot_network(rows, theme, f"Sent bytes of the stations, {label}", network)
    plot_latency(rows, theme, f"Processing-time latency, {label}", latency)
    print(f"\nwrote {network} and {latency}")


if __name__ == "__main__":
    main()
