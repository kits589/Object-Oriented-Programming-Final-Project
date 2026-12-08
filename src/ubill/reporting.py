"""Figures for the project report and the dashboard.

Built here rather than in the dashboard so that the screen and the report show
the same chart from the same data, and so that a figure can be regenerated
from the command line without starting a web server.

Colours are assigned by the job they do: one hue for a single measure, two
contrasting hues where two series must be told apart, and the reserved status
colours only for severity. Every chart carrying more than one series carries a
legend, so nothing depends on colour alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

SURFACE = "#fcfcfb"

INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8984",
       "grid": "#e3e2dd"}

SERIES = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a"}

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a",
          "critical": "#d03b3b"}

FIGURES = Path("figures")


def house_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK["grid"],
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": INK["grid"],
        "grid.linewidth": 0.7,
        "xtick.color": INK["secondary"],
        "ytick.color": INK["secondary"],
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "font.size": 9,
    })


def _write(fig: plt.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return target


def tariff_curve(tariff, path: str | Path = FIGURES / "ub1_tariff_curve.png",
                 ceiling: int = 400) -> Path:
    """What the stepped domestic tariff costs, and what it costs per unit.

    The two lines answer different questions and share no axis, so they are
    drawn as two panels rather than forced onto one chart with two scales.
    The lower panel is the one that shows the policy: the effective rate
    starts low and rises towards the top band, which is the lifeline subsidy
    being withdrawn as consumption grows.
    """
    house_style()
    from .units import Quantity

    units = np.arange(5, ceiling + 1, 5)
    totals, effective = [], []
    for value in units:
        charges = tariff.schedule.charges(Quantity.kwh(int(value)))
        amount = sum(float(c.amount.amount) for c in charges)
        totals.append(amount)
        effective.append(amount / value)

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.2, 5.0), sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1]})

    top.plot(units, totals, color=SERIES["blue"])
    top.set_ylabel("Energy charge (UGX)")
    top.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    top.set_title("The domestic tariff, and what it costs per unit")

    bottom.plot(units, effective, color=SERIES["orange"])
    bottom.set_ylabel("Effective UGX per kWh")
    bottom.set_xlabel("Consumption in the period (kWh)")

    for band in tariff.schedule.bands:
        if band.ceiling is None:
            continue
        edge = float(band.ceiling.value)
        for axis in (top, bottom):
            axis.axvline(edge, color=INK["muted"], linewidth=0.9,
                         linestyle=":", zorder=0)
        bottom.annotate(f"band edge\n{edge:,.0f} kWh", xy=(edge, min(effective)),
                        xytext=(6, 14), textcoords="offset points",
                        fontsize=7.5, color=INK["muted"])
    return _write(fig, path)


def revenue_by_basis(run_frame: pd.DataFrame, basis_totals: Mapping[str, float],
                     path: str | Path = FIGURES / "ub2_revenue_basis.png") -> Path:
    """Where a billing run's revenue comes from. One measure, one colour."""
    house_style()
    items = sorted(basis_totals.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ") for k, _ in items]
    values = [v / 1e6 for _, v in items]

    fig, ax = plt.subplots(figsize=(6.2, max(2.6, 0.45 * len(items) + 1.3)))
    positions = np.arange(len(items))
    ax.barh(positions, values, height=0.6, color=SERIES["blue"],
            edgecolor=SURFACE, linewidth=2)
    for y, value in zip(positions, values):
        ax.text(value + max(values) * 0.015, y, f"{value:,.1f}m", va="center",
                fontsize=8, color=INK["secondary"])
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel("Revenue (UGX millions)")
    ax.set_title("Billed revenue by the basis each charge was levied on")
    ax.grid(axis="y", visible=False)
    return _write(fig, path)


def inspection_programme(programme: pd.DataFrame,
                         path: str | Path = FIGURES / "ub3_programme.png") -> Path:
    """What a month of inspections returns at each team capacity."""
    house_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.plot(programme["visits"], programme["precision_by_score"],
            color=SERIES["blue"], marker="o", markersize=4.5,
            label="Visits that find tampering")
    ax.plot(programme["visits"], programme["recall"], color=SERIES["orange"],
            marker="o", markersize=4.5, label="Share of all tampering found")
    for _, row in programme.iterrows():
        ax.annotate(f"{row['precision_by_score']:.0%}",
                    xy=(row["visits"], row["precision_by_score"]),
                    xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8, color=INK["secondary"])
    ax.set_xlabel("Premises inspected (ranked by score)")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.16)
    ax.set_title("What an inspection programme returns at each capacity")
    ax.legend(loc="center left")
    return _write(fig, path)


def recall_by_kind(by_kind: pd.DataFrame,
                   path: str | Path = FIGURES / "ub4_kind_recall.png") -> Path:
    """Recall per tampering pattern, against how much load each one hides."""
    house_style()
    frame = by_kind.sort_values("recall")
    labels = [k.replace("_", " ") for k in frame["kind"]]
    positions = np.arange(len(frame))

    fig, ax = plt.subplots(figsize=(6.4, max(2.8, 0.55 * len(frame) + 1.4)))
    ax.barh(positions, frame["recall"], height=0.58, color=SERIES["blue"],
            edgecolor=SURFACE, linewidth=2)
    for y, (_, row) in zip(positions, frame.iterrows()):
        ax.text(row["recall"] + 0.015, y,
                f"{row['recall']:.0%}  ({int(row['found'])}/{int(row['injected'])}, "
                f"{row['share_registered']:.0%} still registered)",
                va="center", fontsize=7.6, color=INK["secondary"])
    ax.set_yticks(positions, labels)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(0, 1.75)
    ax.set_xlabel("Recall")
    ax.set_title("Detection by tampering pattern")
    ax.grid(axis="y", visible=False)
    return _write(fig, path)


def detector_precision(by_detector: pd.DataFrame,
                       path: str | Path = FIGURES / "ub5_detectors.png") -> Path:
    """Per-detector precision, with how often each one fired."""
    house_style()
    frame = by_detector.sort_values("precision")
    positions = np.arange(len(frame))

    fig, ax = plt.subplots(figsize=(6.3, max(2.6, 0.45 * len(frame) + 1.3)))
    ax.barh(positions, frame["precision"], height=0.6, color=SERIES["blue"],
            edgecolor=SURFACE, linewidth=2)
    for y, (_, row) in zip(positions, frame.iterrows()):
        ax.text(row["precision"] + 0.015, y,
                f"{row['precision']:.0%}  ({int(row['fired'])} fired)",
                va="center", fontsize=8, color=INK["secondary"])
    ax.set_yticks(positions, [d.replace("_", " ").title()
                              for d in frame["detector"]])
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(0, 1.34)
    ax.set_xlabel("Share of firings that were genuine tampering")
    ax.set_title("Precision of each detector, with firing volume")
    ax.grid(axis="y", visible=False)
    return _write(fig, path)


def recall_by_evidence(by_evidence: pd.DataFrame,
                       path: str | Path = FIGURES / "ub6_evidence.png") -> Path:
    """Recall against how long the interference has been running."""
    house_style()
    positions = np.arange(len(by_evidence))
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.bar(positions, by_evidence["recall"], width=0.58, color=SERIES["blue"],
           edgecolor=SURFACE, linewidth=2)
    for x, (_, row) in zip(positions, by_evidence.iterrows()):
        ax.text(x, row["recall"] + 0.03,
                f"{row['recall']:.0%}\n{int(row['found'])}/{int(row['injected'])}",
                ha="center", fontsize=8, color=INK["secondary"])
    ax.set_xticks(positions, by_evidence["elapsed_periods"])
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Billing periods since the interference began")
    ax.set_ylabel("Recall")
    ax.set_title("Detection improves with the evidence available")
    ax.grid(axis="x", visible=False)
    return _write(fig, path)


def tampered_account(history, event, estimated_index: int | None,
                     path: str | Path = FIGURES / "ub7_account.png") -> Path:
    """One account's consumption, with the true and estimated onset marked.

    The clearest single picture of what the system does: a level that steps
    down and stays down, the period the detector says it changed, and the
    period it actually did.
    """
    house_style()
    daily = [float(v) for v in history.daily()]
    labels = [p.period.month_label for p in history.points]
    positions = np.arange(len(daily))

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(positions, daily, color=SERIES["blue"], marker="o", markersize=3.4,
            label="Registered consumption")

    if event is not None and 0 <= event.began_in < len(daily):
        ax.axvline(event.began_in, color=STATUS["critical"], linewidth=1.6,
                   label=f"Interference began ({event.kind})")
    if estimated_index is not None and 0 <= estimated_index < len(daily):
        ax.axvline(estimated_index, color=SERIES["orange"], linewidth=1.6,
                   linestyle="--", label="Detected onset")

    step = max(1, len(labels) // 8)
    ax.set_xticks(positions[::step], labels[::step], rotation=45, ha="right")
    ax.set_ylabel("kWh per day")
    ax.set_title(f"Account {history.account_no}: a level that stepped down and stayed")
    ax.legend(loc="upper right")
    return _write(fig, path)


def onset_error(onset: pd.DataFrame,
                path: str | Path = FIGURES / "ub8_onset_error.png") -> Path:
    """How far the detector's dating of the onset is from the truth."""
    house_style()
    errors = onset["error_periods"].to_numpy()
    low, high = int(errors.min()), int(errors.max())
    edges = np.arange(low - 0.5, high + 1.5, 1.0)

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.hist(errors, bins=edges, color=SERIES["blue"], edgecolor=SURFACE,
            linewidth=1.5)
    ax.axvline(0, color=INK["muted"], linewidth=1.0, linestyle=":")
    ax.set_xlabel("Periods between the estimated onset and the true one")
    ax.set_ylabel("Accounts")
    ax.set_title("Accuracy of the dating of the onset")
    ax.grid(axis="x", visible=False)
    median = float(np.median(np.abs(errors)))
    ax.annotate(f"median absolute error {median:.0f} periods",
                xy=(0.02, 0.92), xycoords="axes fraction", fontsize=8,
                color=INK["secondary"])
    return _write(fig, path)


def exception_mix(counts: Mapping[str, int],
                  path: str | Path = FIGURES / "ub9_exceptions.png") -> Path:
    """Why accounts could not be billed this cycle."""
    house_style()
    items = sorted(counts.items(), key=lambda kv: kv[1])
    labels = [k.replace("Error", "").replace("Fault", "") for k, _ in items]
    values = [v for _, v in items]
    positions = np.arange(len(items))

    fig, ax = plt.subplots(figsize=(5.8, max(2.4, 0.45 * len(items) + 1.2)))
    ax.barh(positions, values, height=0.58, color=SERIES["blue"],
            edgecolor=SURFACE, linewidth=2)
    for y, value in zip(positions, values):
        ax.text(value + max(values) * 0.02, y, str(value), va="center",
                fontsize=8, color=INK["secondary"])
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel("Accounts")
    ax.set_title("The exception register: why accounts were not billed")
    ax.grid(axis="y", visible=False)
    return _write(fig, path)


def write_all(tariff, basis_totals: Mapping[str, float],
              run_frame: pd.DataFrame, programme: pd.DataFrame,
              by_kind: pd.DataFrame, by_detector: pd.DataFrame,
              by_evidence: pd.DataFrame, onset: pd.DataFrame,
              exceptions: Mapping[str, int],
              example: tuple | None = None,
              directory: str | Path = FIGURES) -> list[Path]:
    """Produce every figure the report uses."""
    directory = Path(directory)
    written = [
        tariff_curve(tariff, directory / "ub1_tariff_curve.png"),
        revenue_by_basis(run_frame, basis_totals,
                         directory / "ub2_revenue_basis.png"),
        inspection_programme(programme, directory / "ub3_programme.png"),
        recall_by_kind(by_kind, directory / "ub4_kind_recall.png"),
        detector_precision(by_detector, directory / "ub5_detectors.png"),
    ]
    if not by_evidence.empty:
        written.append(recall_by_evidence(by_evidence,
                                          directory / "ub6_evidence.png"))
    if example is not None:
        history, event, estimated = example
        written.append(tampered_account(history, event, estimated,
                                        directory / "ub7_account.png"))
    if not onset.empty:
        written.append(onset_error(onset, directory / "ub8_onset_error.png"))
    if exceptions:
        written.append(exception_mix(exceptions, directory / "ub9_exceptions.png"))
    return written
