"""Draw the architecture and class diagrams for the project report.

Generated rather than drawn, so that a diagram in the report can be corrected
when the code changes instead of slowly becoming a description of an earlier
version of the system.

    python tools/diagrams.py [output-directory]
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ubill.reporting import INK, SERIES, SURFACE                  # noqa: E402

PANEL = "#eef4fd"
PANEL_EDGE = "#c6dcf8"
CARD = "#ffffff"
ABSTRACT = "#f3f7fe"


@dataclass(frozen=True)
class Card:
    """A labelled rectangle, positioned by its lower-left corner."""

    x: float
    y: float
    width: float
    height: float
    title: str
    detail: tuple[str, ...] = ()
    fill: str = CARD
    edge: str = SERIES["blue"]
    title_size: float = 9.0
    detail_size: float = 7.1

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def top(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height

    @property
    def bottom(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y

    def draw(self, ax) -> Card:
        ax.add_patch(FancyBboxPatch(
            (self.x, self.y), self.width, self.height,
            boxstyle="round,pad=0.004,rounding_size=0.012", linewidth=1.25,
            edgecolor=self.edge, facecolor=self.fill, zorder=3))
        if self.detail:
            # Title and detail share the box evenly, so a third line cannot
            # fall out of the bottom of a card sized for two.
            rows = len(self.detail) + 2
            ax.text(self.x + self.width / 2,
                    self.y + self.height * (1 - 1 / rows), self.title,
                    ha="center", va="center", fontsize=self.title_size,
                    fontweight="bold", color=INK["primary"], zorder=4)
            for i, line in enumerate(self.detail):
                ax.text(self.x + self.width / 2,
                        self.y + self.height * (1 - (i + 2) / rows), line,
                        ha="center", va="center", fontsize=self.detail_size,
                        color=INK["secondary"], zorder=4)
        else:
            ax.text(*self.centre, self.title, ha="center", va="center",
                    fontsize=self.title_size, fontweight="bold",
                    color=INK["primary"], zorder=4)
        return self


def panel(ax, x, y, width, height, label) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.004,rounding_size=0.01",
        linewidth=1.0, edgecolor=PANEL_EDGE, facecolor=PANEL, zorder=1))
    ax.text(x + 0.011, y + height - 0.019, label, ha="left", va="top",
            fontsize=7.6, fontweight="bold", color=SERIES["blue"], zorder=2)


def flow(ax, start, end, colour=INK["secondary"], dashed=False, width=1.2):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10, linewidth=width,
        color=colour, zorder=5, shrinkA=2, shrinkB=2,
        linestyle="--" if dashed else "-"))


def canvas(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def finish(fig, path: Path, title: str, subtitle: str) -> Path:
    fig.axes[0].text(0.5, 0.985, title, ha="center", va="top", fontsize=13,
                     fontweight="bold", color=INK["primary"])
    fig.axes[0].text(0.5, 0.952, subtitle, ha="center", va="top", fontsize=7.6,
                     color=INK["muted"])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def architecture(path: Path) -> Path:
    """The two halves of the system and the domain they share."""
    fig, ax = canvas(9.8, 7.4)

    panel(ax, 0.02, 0.825, 0.96, 0.10, "Presentation")
    Card(0.07, 0.838, 0.37, 0.055, "Streamlit dashboard",
         ("billing · inspection queue · performance",),
         detail_size=6.8).draw(ax)
    Card(0.56, 0.838, 0.37, 0.055, "Command line",
         ("bill · screen · evaluate · tariffs · figures",),
         detail_size=6.8).draw(ax)

    panel(ax, 0.02, 0.455, 0.47, 0.35, "Billing engine")
    billing = Card(0.05, 0.705, 0.41, 0.058, "BillingRun",
                   ("one process over every customer class",),
                   detail_size=6.8).draw(ax)
    tariffs = Card(0.05, 0.585, 0.41, 0.085, "TariffBook",
                   ("Domestic · Commercial · Industrial · Prepaid",
                    "four structures behind one contract"),
                   detail_size=6.8).draw(ax)
    Card(0.05, 0.47, 0.195, 0.085, "LevyCascade",
         ("each levy on", "its own base")).draw(ax)
    Card(0.265, 0.47, 0.195, 0.085, "Bill",
         ("composed of", "Charge objects")).draw(ax)

    panel(ax, 0.51, 0.455, 0.47, 0.35, "Revenue protection")
    engine = Card(0.54, 0.705, 0.41, 0.058, "RevenueProtectionEngine",
                  ("fuses the detectors, ranks by value at risk",),
                  detail_size=6.8).draw(ax)
    detectors = Card(0.54, 0.585, 0.41, 0.085, "Five detectors",
                     ("own history · sustained drop · zero",
                      "seasonal residual · peer group"),
                     detail_size=6.8).draw(ax)
    Card(0.54, 0.47, 0.195, 0.085, "ConsumptionPanel",
         ("every account's", "series")).draw(ax)
    Card(0.755, 0.47, 0.195, 0.085, "InspectionQueue",
         ("a day's work", "per feeder")).draw(ax)

    panel(ax, 0.02, 0.235, 0.96, 0.19, "Shared domain")
    Card(0.05, 0.325, 0.275, 0.062, "Quantity · Unit",
         ("kWh, kVA and days cannot mix",), detail_size=6.8).draw(ax)
    Card(0.3625, 0.325, 0.275, 0.062, "Money · Rate",
         ("rates stay exact; charges round once",),
         detail_size=6.8).draw(ax)
    Card(0.675, 0.325, 0.275, 0.062, "ReadingRegister",
         ("rollover, and what is not a rollover",),
         detail_size=6.8).draw(ax)
    Card(0.05, 0.248, 0.275, 0.062, "Customer · Meter",
         ("the customer book",), detail_size=6.8).draw(ax)
    Card(0.3625, 0.248, 0.275, 0.062, "BillingPeriod",
         ("days, inclusive of both ends",), detail_size=6.8).draw(ax)
    Card(0.675, 0.248, 0.275, 0.062, "BillingError",
         ("survivable vs run-stopping",), detail_size=6.8).draw(ax)

    panel(ax, 0.02, 0.025, 0.96, 0.185, "Sources and measurement")
    Card(0.08, 0.108, 0.36, 0.062, "SyntheticUtility",
         ("readings, not consumption; known tampering",),
         detail_size=6.8).draw(ax)
    Card(0.56, 0.108, 0.36, 0.062, "ProtectionEvaluator",
         ("precision · recall · lift · onset dating",),
         detail_size=6.8).draw(ax)
    Card(0.3, 0.04, 0.4, 0.052, "ExceptionRegister",
         ("the accounts that could not be billed",),
         title_size=8.4, detail_size=6.6).draw(ax)

    flow(ax, (0.5, 0.838), (0.5, 0.775))
    flow(ax, (0.44, 0.838), (0.26, 0.765))
    flow(ax, (0.56, 0.838), (0.74, 0.765))
    flow(ax, billing.bottom, tariffs.top)
    flow(ax, engine.bottom, detectors.top)
    flow(ax, (0.25, 0.425), (0.25, 0.468), dashed=True)
    flow(ax, (0.75, 0.425), (0.75, 0.468), dashed=True)
    flow(ax, (0.26, 0.172), (0.26, 0.233), dashed=True)
    flow(ax, (0.74, 0.233), (0.74, 0.172), dashed=True)

    return finish(fig, path, "System architecture",
                  "Two halves over one domain. Solid arrows carry data "
                  "through a run; dashed arrows are dependencies.")


def contracts(path: Path) -> Path:
    """The abstract classes and what implements them."""
    fig, ax = canvas(10.2, 7.0)

    Card(0.055, 0.815, 0.41, 0.085, "« abstract »  Tariff",
         ("+ charges_for(consumption, period, customer)",
          "template: checks class and unit, then delegates"),
         fill=ABSTRACT, edge=SERIES["orange"], title_size=9.5,
         detail_size=6.9).draw(ax)
    Card(0.535, 0.815, 0.41, 0.085, "« abstract »  AnomalyDetector",
         ("+ score(history, panel) -> DetectorScore | None",
          "template: refuses too little history first"),
         fill=ABSTRACT, edge=SERIES["orange"], title_size=9.5,
         detail_size=6.9).draw(ax)

    tariffs = [
        ("DomesticTariff", "lifeline block, then steps"),
        ("CommercialTariff", "flat rate and a standing charge"),
        ("IndustrialTariff", "energy, demand, power factor"),
        ("PrepaidTariff", "one rate, and units for a payment"),
    ]
    detectors = [
        ("OwnHistoryDetector", "against its own median"),
        ("SustainedDropDetector", "changepoint, and its date"),
        ("ZeroConsumptionDetector", "registering nothing"),
        ("SeasonalResidualDetector", "season removed first"),
        ("PeerGroupDetector", "fell when peers did not"),
    ]

    for i, (name, note) in enumerate(tariffs):
        y = 0.655 - i * 0.078
        Card(0.055, y, 0.41, 0.056, name, (note,), title_size=8.2,
             detail_size=6.7).draw(ax)
    for i, (name, note) in enumerate(detectors):
        y = 0.655 - i * 0.078
        Card(0.535, y, 0.41, 0.056, name, (note,), title_size=8.2,
             detail_size=6.7).draw(ax)

    flow(ax, (0.26, 0.717), (0.26, 0.815), colour=SERIES["orange"], width=1.4)
    flow(ax, (0.74, 0.717), (0.74, 0.815), colour=SERIES["orange"], width=1.4)
    for i in range(1, 4):
        ax.plot([0.26, 0.26], [0.655 - i * 0.078 + 0.056, 0.717],
                color=PANEL_EDGE, linewidth=1.0, zorder=2)
    for i in range(1, 5):
        ax.plot([0.74, 0.74], [0.655 - i * 0.078 + 0.056, 0.717],
                color=PANEL_EDGE, linewidth=1.0, zorder=2)

    Card(0.055, 0.175, 0.41, 0.095, "« abstract »  Levy",
         ("+ charge_for(bill) -> Charge | None",
          "resolves its declared basis from the bill"),
         fill=ABSTRACT, edge=SERIES["orange"], title_size=9.0,
         detail_size=6.8).draw(ax)
    Card(0.055, 0.09, 0.197, 0.062, "PercentageLevy",
         ("REL · Excise · VAT",), title_size=7.8,
         detail_size=6.6).draw(ax)
    Card(0.268, 0.09, 0.197, 0.062, "ArrearsRecovery",
         ("not a percentage",), title_size=7.8, detail_size=6.6).draw(ax)
    flow(ax, (0.154, 0.152), (0.154, 0.175), colour=SERIES["orange"])
    flow(ax, (0.366, 0.152), (0.366, 0.175), colour=SERIES["orange"])

    Card(0.535, 0.09, 0.41, 0.18, "Composition, not inheritance",
         ("BillingRun owns a TariffBook and a LevyCascade",
          "a Tariff has a BandedSchedule; it is not one",
          "a Bill is composed of Charge objects and derives its total"),
         fill="#fdf5f0", edge=SERIES["aqua"], title_size=9.0,
         detail_size=6.9).draw(ax)

    return finish(fig, path, "Class structure",
                  "Orange arrows are inheritance. Each abstract class holds "
                  "a contract and no domain arithmetic.")


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for written in (architecture(out / "ub0_architecture.png"),
                    contracts(out / "ub0_classes.png")):
        print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
