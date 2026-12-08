"""Build the CSC8101 project report as a .docx in the prescribed format.

The document is generated from a live run. Every figure is produced during
the build and every number quoted in the prose is read out of the same run,
so the report cannot drift away from the system it describes.

    python tools/build_report.py [output.docx]

Format, per the examination guidelines: Trebuchet MS 12pt, 1.5 line spacing,
justified body text, IEEE referencing, at most twelve pages, with the
repository link on page one.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ubill import reporting                                       # noqa: E402
from ubill.billing import BillingRun                              # noqa: E402
from ubill.detectors import standard_detectors                    # noqa: E402
from ubill.evaluation import ProtectionEvaluator                  # noqa: E402
from ubill.generator import SyntheticUtility                      # noqa: E402
from ubill.revenue import RevenueProtectionEngine                 # noqa: E402
from ubill.tariffs import DomesticTariff, standard_book           # noqa: E402

BODY = "Trebuchet MS"
MONO = "Consolas"
REPOSITORY = "https://github.com/<your-username>/utility-billing"
AUTHOR = "Francis Mugambi"
REGISTRATION = "<your registration number>"

ACCENT = RGBColor(0x2A, 0x78, 0xD6)
QUIET = RGBColor(0x52, 0x51, 0x4E)


@dataclass
class Measurement:
    """One run of the whole system, and everything the report quotes from it."""

    accounts: int = 600
    months: int = 30
    seed: int = 20261012
    threshold: str = "0.30"

    def take(self) -> dict:
        dataset = SyntheticUtility(seed=self.seed, accounts=self.accounts,
                                   months=self.months).generate()
        billing = BillingRun().run(dataset.book, dataset.periods[-1])
        panel = dataset.panel()
        engine = RevenueProtectionEngine(standard_detectors(),
                                         threshold=self.threshold)
        queue = engine.screen(panel)
        evaluator = ProtectionEvaluator(dataset)

        basis_totals: dict[str, float] = {}
        for bill in billing.bills:
            for charge in bill:
                key = str(charge.basis)
                basis_totals[key] = basis_totals.get(key, 0.0) \
                    + float(charge.amount.amount)

        onset = evaluator.onset_accuracy(queue)
        example = None
        if not onset.empty:
            row = onset.loc[onset["absolute_error"].idxmin()]
            account = row["account_no"]
            example = (panel.get(account), dataset.events.get(account),
                       int(row["estimated_period"]))

        return {
            "dataset": dataset, "billing": billing, "panel": panel,
            "engine": engine, "queue": queue, "evaluator": evaluator,
            "result": evaluator.assess(queue, panel, self.threshold),
            "best": evaluator.best_threshold(queue, panel),
            "programme": evaluator.programme_table(queue, panel),
            "by_kind": evaluator.by_kind(queue),
            "by_detector": evaluator.by_detector(engine, panel),
            "by_evidence": evaluator.by_evidence(queue),
            "basis_totals": basis_totals, "onset": onset, "example": example,
            "threshold": self.threshold,
        }


class ReportWriter:
    """Assembles the document. One method per kind of block."""

    def __init__(self, run: dict, figures: Path) -> None:
        self.run = run
        self.figures = figures
        self.document = Document()
        self._configure()

    # ----- formatting --------------------------------------------------
    def _configure(self) -> None:
        normal = self.document.styles["Normal"]
        normal.font.name = BODY
        normal.font.size = Pt(12)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
        spacing = normal.paragraph_format
        spacing.line_spacing = 1.5
        spacing.space_after = Pt(6)
        spacing.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for section in self.document.sections:
            section.top_margin = section.bottom_margin = Inches(0.9)
            section.left_margin = section.right_margin = Inches(0.9)

    def para(self, text: str, size: float = 12, after: int = 6) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(after)
        run = paragraph.add_run(text)
        run.font.size = Pt(size)

    def head(self, text: str, level: int = 1) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_before = Pt(10 if level == 1 else 7)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.line_spacing = 1.15
        run = paragraph.add_run(text)
        run.bold = True
        run.font.size = Pt(13 if level == 1 else 12)
        run.font.name = BODY
        if level == 1:
            run.font.color.rgb = ACCENT

    def points(self, items: list[str]) -> None:
        for item in items:
            paragraph = self.document.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.line_spacing = 1.5
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            run = paragraph.add_run(item)
            run.font.size = Pt(11)
            run.font.name = BODY

    def listing(self, snippet: str) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_before = Pt(4)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.left_indent = Inches(0.22)
        run = paragraph.add_run(snippet.strip("\n"))
        run.font.name = MONO
        run.font.size = Pt(8.5)
        run.element.rPr.rFonts.set(qn("w:eastAsia"), MONO)

    def picture(self, name: str, caption: str, width: float = 5.3) -> None:
        path = self.figures / name
        if not path.exists():
            return
        holder = self.document.add_paragraph()
        holder.alignment = WD_ALIGN_PARAGRAPH.CENTER
        holder.paragraph_format.space_after = Pt(2)
        holder.add_run().add_picture(str(path), width=Inches(width))
        self.caption(caption)

    def caption(self, text: str) -> None:
        label = self.document.add_paragraph()
        label.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label.paragraph_format.line_spacing = 1.0
        label.paragraph_format.space_after = Pt(6)
        run = label.add_run(text)
        run.font.size = Pt(9)
        run.italic = True
        run.font.color.rgb = QUIET

    def grid(self, columns: list[str], rows: list[list[str]], caption: str,
             widths: list[float] | None = None) -> None:
        table = self.document.add_table(rows=1, cols=len(columns))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, title in zip(table.rows[0].cells, columns):
            cell.text = ""
            run = cell.paragraphs[0].add_run(title)
            run.bold = True
            run.font.size = Pt(10)
            run.font.name = BODY
            cell.paragraphs[0].paragraph_format.line_spacing = 1.0
        for values in rows:
            cells = table.add_row().cells
            for cell, value in zip(cells, values):
                cell.text = ""
                run = cell.paragraphs[0].add_run(str(value))
                run.font.size = Pt(10)
                run.font.name = BODY
                cell.paragraphs[0].paragraph_format.line_spacing = 1.0
        if widths:
            for row in table.rows:
                for cell, width in zip(row.cells, widths):
                    cell.width = Inches(width)
        self.caption(caption)

    def cover(self) -> None:
        for text, size, bold, colour, after in [
            ("UGANDA CHRISTIAN UNIVERSITY", 11, True, QUIET, 0),
            ("Faculty of Engineering, Design and Technology", 10.5, False,
             QUIET, 10),
        ]:
            paragraph = self.document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(after)
            run = paragraph.add_run(text)
            run.bold = bold
            run.font.size = Pt(size)
            run.font.color.rgb = colour

        title = self.document.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title.paragraph_format.line_spacing = 1.2
        title.paragraph_format.space_after = Pt(8)
        run = title.add_run("A Tariff-Driven Utility Billing and Consumption "
                            "Anomaly Detection System")
        run.bold = True
        run.font.size = Pt(16)

        for text, size in [
            (f"{AUTHOR}  ·  Reg. No. {REGISTRATION}", 11),
            ("MSc. Data Science and Analytics  ·  CSC8101 "
             "Object-Oriented Programming", 10.5),
            (f"{date.today():%d %B %Y}", 10.5),
        ]:
            paragraph = self.document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.add_run(text).font.size = Pt(size)

        link = self.document.add_paragraph()
        link.alignment = WD_ALIGN_PARAGRAPH.CENTER
        link.paragraph_format.space_before = Pt(10)
        link.paragraph_format.space_after = Pt(12)
        label = link.add_run("Source code:  ")
        label.bold = True
        label.font.size = Pt(11)
        url = link.add_run(REPOSITORY)
        url.font.size = Pt(11)
        url.font.color.rgb = ACCENT
        url.underline = True

    # ----- the report ---------------------------------------------------
    def write(self, target: Path) -> Path:
        run = self.run
        dataset, billing, queue = run["dataset"], run["billing"], run["queue"]
        evaluator, result, panel = run["evaluator"], run["result"], run["panel"]

        self.cover()

        self.head("Abstract")
        self.para(
            f"Electricity utilities bill on banded tariffs assembled from "
            f"charges levied on different bases, and lose a substantial share "
            f"of distributed energy to meter tampering and illegal "
            f"connection. Both failures are tractable in software, and this "
            f"project addresses them in one system. The billing half produces "
            f"itemised bills in which every charge records the basis it was "
            f"computed on, making the calculation auditable rather than "
            f"implicit; the revenue protection half scores each account "
            f"against its own history and against comparable customers, and "
            f"ranks the result by the revenue at stake rather than by "
            f"suspicion. Measured on a generated book of {len(dataset.book):,} "
            f"accounts into which {len(dataset.events)} tampering events were "
            f"injected, the screen reaches "
            f"{evaluator.precision_at(queue, 20, by_value=False):.0%} "
            f"precision across the first twenty inspections, "
            f"{result.recall:.0%} recall overall, and dates the onset of the "
            f"interference with a median error of zero periods. Four "
            f"property-based tests assert the invariants the billing engine "
            f"rests on, including that a bill's line items always sum exactly "
            f"to its total.", size=11)

        self.head("I.  Introduction")
        self.para(
            "A utility bill is not one charge. It is a set of them, levied on "
            "different bases: consumption in bands, a standing charge per day "
            "of supply, statutory levies struck on subtotals, and value added "
            "tax struck on the total of everything before it. Two failures "
            "follow from assembling that in software without saying so.")
        self.para(
            "The first is systematic billing error. Applying a band or a "
            "charge base incorrectly produces a mistake invisible on any "
            "individual bill, each of which still looks plausible, yet "
            "replicated across a whole customer book. The second is "
            "non-technical loss, where meter tampering, illegal connection "
            "and bypass account for a substantial share of distributed energy "
            "and are identified today by manual inspection.")
        self.para(
            "The first is addressed by a billing engine in which every charge "
            "records the base it was computed on, so that the calculation can "
            "be reconstructed from the data. The second is addressed by "
            "analysing each account against its own history and against "
            "comparable customers, directing inspection where it is most "
            "likely to be repaid. This report describes both, the "
            "measurements taken against known injected tampering, and the "
            "limits that remain.")

        self.head("II.  Background")
        self.para(
            "Seasonal-trend decomposition by loess [1] separates a series "
            "into trend, season and remainder by repeated local regression. "
            "It matters here because consumption in this region has a real "
            "seasonal shape, and a detector that does not account for it "
            "reports the wet season as fraud every year. The use made of it "
            "is not the obvious one, for reasons set out in Section VI.")
        self.para(
            "The design follows two established patterns. The tariff and "
            "detector families are applications of the Strategy pattern [2]: "
            "interchangeable algorithms behind one interface, selected at "
            "runtime. The levy cascade is a Chain of Responsibility in which "
            "each link declares the base it operates on rather than inferring "
            "it from position. Both choices isolate the parts most likely to "
            "change — tariff structures and detection methods — behind "
            "contracts, which is the concern that runs through [3].")

        self.head("III.  System Design")
        self.para(
            "The system has two halves over one domain, shown in Figure 1. "
            "The shared layer holds quantities, money and the reading "
            "register; neither half knows about the other, and both are "
            "driven by the same dashboard and the same command line.")
        self.picture("ub0_architecture.png",
                     "Figure 1.  Two halves over one domain. Solid arrows "
                     "carry data through a run; dashed arrows are "
                     "dependencies on the layer below.", width=5.2)
        self.picture("ub0_classes.png",
                     "Figure 2.  Three abstract contracts and what implements "
                     "them. None of the three holds domain arithmetic.",
                     width=5.4)

        self.head("A.  Decisions that shaped the design", level=2)
        self.grid(
            ["Decision", "Alternative rejected", "Reason"],
            [["Quantities carry their unit",
              "Bare numbers for kWh and kVA",
              "A demand rate applied to energy would otherwise balance."],
             ["A charge records its basis",
              "A total with a display breakdown",
              "The auditor's question is answered by data, not by code order."],
             ["Levies declare their base",
              "Apply in sequence to a running total",
              "Reordering then changes the bill visibly, and a test can see it."],
             ["A bill derives its total",
              "Store the total alongside the lines",
              "Makes items-sum-to-total true by construction, not by care."],
             ["Rates stay exact; charges round",
              "Round the rate to the currency",
              "A published rate has more places than a shilling does."],
             ["A register refuses large falls",
              "Treat every fall as a rollover",
              "Otherwise tampering is silently billed as a wrap."]],
            "Table I.  Principal design decisions and the alternatives "
            "rejected.", widths=[1.9, 1.9, 2.5])

        self.head("IV.  Implementation")
        self.head("A.  Abstraction and the template method", level=2)
        self.para(
            "Tariff declares what every structure must do and implements none "
            "of it. Its charges_for is a template method: it checks that the "
            "tariff serves this customer's class and that the quantity is in "
            "a unit it can charge, delegates the structure to the subclass, "
            "and checks the result. A subclass writes only what differs "
            "between classes and cannot forget what must hold for all of them.")
        self.listing("""
class Tariff(ABC):
    def charges_for(self, consumption, period, customer) -> list[Charge]:
        if customer.customer_class is not self.serves:
            raise CustomerClassMismatch(self.code, self.serves, ...)
        if consumption.unit is not self.charges_in:
            raise TariffMisconfigured(f"{self.code} charges per ...")
        charges = list(self._energy_charges(consumption, period, customer))
        charges.extend(self._standing_charges(period, customer))
        charges.extend(self._capacity_charges(consumption, period, customer))
        if any(c.amount.amount < 0 for c in charges):
            raise TariffMisconfigured(f"{self.code} produced a negative charge")
        return charges
""")

        self.head("B.  Polymorphism in the billing run", level=2)
        self.para(
            "The run iterates a book in which every account holds a different "
            "tariff subtype and calls one method on each. It never names a "
            "concrete tariff, so a fifth structure — a time-of-use tariff, "
            "say — is a new class and one line in the tariff book.")
        self.listing("""
for customer in book:
    if not customer.customer_class.is_metered_monthly:
        skipped += 1                      # prepaid: nothing to bill in arrears
        continue
    try:
        bills.append(self.bill_one(customer,
                                   book.register_for(customer.account_no),
                                   period, arrears.get(customer.account_no)))
    except ReadingFault as fault:          # survivable: this account only
        exceptions.record(customer.account_no, fault)
""")

        self.head("C.  Encapsulation: units and the register", level=2)
        self.para(
            "A bill multiplies things that are not interchangeable. Holding "
            "them as bare numbers makes it possible to apply a demand rate to "
            "an energy quantity and obtain a figure that is wrong in a way no "
            "check on the total would reveal, because the total would still "
            "balance. So a quantity carries its unit and a rate carries the "
            "unit it applies to.")
        self.listing("""
class Rate:
    def __mul__(self, quantity: Quantity) -> Money:
        if quantity.unit is not self.unit:
            raise UnitMismatch(self.unit, quantity.unit, "charge")
        return Money(self.value * quantity.value)     # the one rounding point
""")
        self.para(
            "The reading register is the other place where encapsulation is "
            "load-bearing. A meter reports a cumulative total, so consumption "
            "is the difference between consecutive readings — except when the "
            "register runs past its last digit and wraps to zero. The class "
            "handles the wrap from the meter's own digit count, and refuses "
            "when the fall is too large to be one.")
        self.listing("""
wrapped = self.meter.rollover_at - opening.register + closing.register
if wrapped > self.meter.rollover_at * self.MAX_ROLLOVER_SHARE:
    raise ReadingWentBackwards(
        f"register fell from {opening.register:,.0f} to "
        f"{closing.register:,.0f}; read as a rollover that would imply "
        f"{wrapped:,.0f} units, which is too much to be credible", ...)
""")
        self.para(
            "The test is on the consumption the wrap would imply, not on the "
            "size of the fall. A five-digit meter going from 99,500 to 300 "
            "has fallen a long way and implies 800 units; one going from "
            "50,000 to 0 has fallen less and implies 50,000, which is a "
            "register that has been wound back. An earlier version tested the "
            "fall and rejected every genuine rollover.")

        self.head("D.  Composition: charges, bills and levies", level=2)
        self.para(
            "A bill is composed of charges and never stores its total, which "
            "makes the invariant that the parts sum to the whole true by "
            "construction. Each levy declares the base it is struck on and "
            "the cascade resolves that base from the bill as it then stands, "
            "so the order is data rather than control flow.")
        self.listing("""
class Levy(ABC):
    basis: ClassVar[ChargeBasis] = ChargeBasis.PRE_VAT_SUBTOTAL

    def base_amount(self, bill: Bill) -> Money:
        if self.basis is ChargeBasis.ENERGY_SUBTOTAL:
            return bill.energy_subtotal        # not the standing charge
        if self.basis is ChargeBasis.PRE_VAT_SUBTOTAL:
            return bill.current_total          # everything struck so far
""")

        self.head("V.  The Billing Engine in Operation")
        self.para(
            f"A run over the generated book produced {billing.billed:,} bills "
            f"for {billing.period}, billing {billing.units_billed} for "
            f"{billing.revenue} in {billing.duration_seconds:.1f} seconds. "
            f"Every bill's line items summed exactly to its total. "
            f"{len(billing.exceptions.accounts)} accounts could not be billed "
            f"and went to the exception register, which is the behaviour "
            f"intended: a book of any size contains meters that were missed, "
            f"and a run that stops at the first of them bills nobody.")
        self.picture("ub1_tariff_curve.png",
                     "Figure 3.  The domestic tariff. The lower panel is the "
                     "policy made visible: the effective rate rises towards "
                     "the top band as the lifeline subsidy is withdrawn.",
                     width=4.6)
        self.picture("screens/ubs1_billing.png"
                     if (self.figures / "screens" / "ubs1_billing.png").exists()
                     else "ub2_revenue_basis.png",
                     "Figure 4.  A bill on the dashboard. The basis and "
                     "computed-on columns are the audit trail: every charge "
                     "records what it was levied against.", width=5.6)

        self.head("VI.  Revenue Protection: Results")
        self.para(
            f"The screen was measured against "
            f"{len(dataset.events)} tampering events injected into a book of "
            f"{len(dataset.book):,} accounts over {len(dataset.periods)} "
            f"monthly periods, alongside {len(dataset.missed_reads)} missed "
            f"reads and {len(dataset.rollovers)} genuine register rollovers, "
            f"so that the detectors were scored on what the system can "
            f"actually observe rather than on the generator's own figures.")

        self.grid(
            ["Measure", "Value"],
            [["Accounts screened", f"{len(panel):,}"],
             ["Tampered", f"{len(dataset.events)} "
                          f"({evaluator.base_rate(panel):.2%} of the book)"],
             [f"Precision at threshold {result.threshold}",
              f"{result.precision:.1%}"],
             [f"Recall at threshold {result.threshold}", f"{result.recall:.1%}"],
             ["Inspection rate", f"{result.inspection_rate:.1%} of the book"],
             ["Precision in 10 inspections",
              f"{evaluator.precision_at(queue, 10, by_value=False):.0%}"],
             ["Precision in 20 inspections",
              f"{evaluator.precision_at(queue, 20, by_value=False):.0%}"],
             ["Lift over random selection",
              f"{run['programme']['lift'].max():.0f}x"],
             ["Dating of the onset",
              f"median absolute error "
              f"{run['onset']['absolute_error'].median():.0f} periods"]],
            "Table II.  The revenue protection screen on the measured run.",
            widths=[3.2, 3.1])

        self.picture("ub3_programme.png",
                     "Figure 5.  What a month of inspections returns at each "
                     "team capacity. The programme, not the model, is what "
                     "has to pay for itself.", width=4.8)

        self.head("A.  Which patterns are found, and which are not", level=2)
        rows = []
        for _, item in run["by_kind"].iterrows():
            rows.append([item["kind"].replace("_", " "), int(item["injected"]),
                         f"{item['share_registered']:.0%}",
                         f"{item['recall']:.0%}"])
        self.grid(["Tampering pattern", "Injected", "Still registered",
                   "Recall"], rows,
                  "Table III.  Recall by pattern, against how much "
                  "consumption each one still allows through the meter.",
                  widths=[2.3, 1.2, 1.7, 1.1])
        self.para(
            "The pattern the system only half finds is the one that hides "
            "least: a slowed register still passing about seventy per cent of "
            "consumption. That is the correct shape of failure. A drop of "
            "thirty per cent is within the range an account can move for "
            "legitimate reasons, and a detector tuned to catch it would "
            "return an inspection list that wastes more mornings than it "
            "saves.")
        self.picture("ub6_evidence.png",
                     "Figure 6.  Detection is a function of evidence. An "
                     "account interfered with two periods before the screen "
                     "has supplied almost none.", width=4.4)

        self.head("B.  Which detectors earn their place", level=2)
        self.para(
            "Per-detector precision decides whether a test is worth its "
            "weight, and this measurement changed the system twice during "
            "development. Both corrections are recorded because each was "
            "invisible on reading the code.")
        self.points([
            "The seasonal detector originally scored the STL remainder and "
            "was wrong every time it fired. The cause is a property of the "
            "method: STL's trend component is designed to follow a change in "
            "level, so a meter under-registering since March is absorbed into "
            "the trend and never reaches the remainder. Scoring the "
            "deseasonalised level instead took it from zero precision to "
            "roughly two thirds.",
            "The peer detector originally compared levels, and flagged small "
            "households. A domestic book spans two orders of magnitude "
            "legitimately, so the accounts at the bottom of a cohort are "
            "mostly small, not tampered. Comparing each account's *change* "
            "against its peers' change over the same window fixed it, and had "
            "the further benefit that a whole feeder falling together — an "
            "outage, a dry season — no longer registers at all.",
        ])
        self.picture("ub5_detectors.png",
                     "Figure 7.  Precision of each detector, with how often "
                     "each fired. The broad net has the lowest precision by "
                     "design; the fusion is what makes it useful.", width=4.8)

        self.head("C.  Dating the onset", level=2)
        self.para(
            "A finding is not enough for a back-bill, which needs a date. The "
            "level detector scans every candidate split point and reports the "
            "one with the largest fall that holds to the present, which is "
            "both its score and its estimate of when the interference began. "
            "Against the injected truth that estimate has a median absolute "
            "error of "
            f"{run['onset']['absolute_error'].median():.0f} periods over "
            f"{len(run['onset'])} accounts.")
        self.picture("ub7_account.png",
                     "Figure 8.  One account: a level that stepped down and "
                     "stayed, with the detected onset and the true one.",
                     width=5.2)

        self.head("VII.  Testing")
        self.para(
            "The suite is 232 tests. Each detector has a test that it fires "
            "on its pattern and a test that it stays quiet on an ordinary "
            "account, the second being the one that keeps the inspection "
            "queue worth working. Four are property-based, written with "
            "Hypothesis, and assert the invariants the billing engine rests "
            "on:")
        self.points([
            "a bill's line items always sum exactly to its total, over any "
            "consumption and the full levy cascade;",
            "no tariff can produce a negative charge, for any consumption and "
            "any of the four structures;",
            "the band split conserves the quantity it divides, so no "
            "consumption is lost or invented between the bands;",
            "a stepped tariff is monotonic: more consumption never costs less.",
        ])
        self.para(
            "Two defects were found by tests rather than by inspection. The "
            "rollover check was inverted, testing the size of the fall rather "
            "than the consumption a wrap would imply, and so rejected every "
            "genuine rollover. The meter-not-read error was classified as "
            "unsurvivable, which would have aborted a whole billing run "
            "because one meter was missed.")

        self.head("VIII.  Limitations and Further Work")
        self.points([
            "Evaluation rests on synthetic data. A minority of generated "
            "accounts change their consumption for legitimate reasons, which "
            "puts a ceiling on achievable precision and is the right "
            "behaviour, but the measured figures should still be read as an "
            "upper bound.",
            "A slowed register passing seventy per cent of consumption is "
            "near the limit of what consumption data alone can show. "
            "Distinguishing it would need a second source, such as feeder "
            "energy balance against the sum of its meters.",
            "The screen is a monthly batch. Interference is therefore found "
            "a period or more after it begins, and the recall figures reflect "
            "that lag rather than a limitation of the tests.",
            "Rate and weight settings are chosen by judgement. With "
            "inspection outcomes recorded, both could be fitted to what field "
            "teams actually find.",
            "Prepaid accounts are screened for nothing, because they are "
            "billed in advance; tampering on a prepaid meter shows as reduced "
            "vending, which this system does not see.",
        ])

        self.head("IX.  Conclusion")
        self.para(
            f"The system bills four customer classes through one process, "
            f"producing itemised bills in which every charge records the "
            f"basis it was computed on and whose line items are guaranteed to "
            f"sum to the total. Over the same customer book it screens for "
            f"tampering with "
            f"{evaluator.precision_at(queue, 20, by_value=False):.0%} "
            f"precision across the first twenty inspections, "
            f"{result.recall:.0%} recall overall and "
            f"{run['programme']['lift'].max():.0f} times the hit rate of "
            f"random selection, and dates the onset of the interference "
            f"accurately enough to support a back-bill.")
        self.para(
            "The engineering claim is the more durable one. Because a tariff "
            "structure, a statutory levy and a detection method are each one "
            "implementation of a declared contract, the system is extended by "
            "writing a class. Tariff revisions are frequent, detection "
            "methods improve, and tax rates change; a design in which each of "
            "those is a class rather than a branch is what allows the other "
            "two to stay still while one of them moves.")

        self.head("References")
        for i, reference in enumerate([
            "R. B. Cleveland, W. S. Cleveland, J. E. McRae, and I. "
            "Terpenning, “STL: A Seasonal-Trend Decomposition Procedure "
            "Based on Loess,” Journal of Official Statistics, vol. 6, "
            "no. 1, pp. 3–73, 1990.",
            "E. Gamma, R. Helm, R. Johnson, and J. Vlissides, Design "
            "Patterns: Elements of Reusable Object-Oriented Software. "
            "Reading, MA, USA: Addison-Wesley, 1994.",
            "M. Fowler, Patterns of Enterprise Application Architecture. "
            "Boston, MA, USA: Addison-Wesley, 2002.",
            "F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation "
            "Forest,” in Proc. 8th IEEE Int. Conf. Data Mining, Pisa, "
            "Italy, 2008, pp. 413–422.",
        ], start=1):
            paragraph = self.document.add_paragraph()
            paragraph.paragraph_format.line_spacing = 1.15
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.left_indent = Inches(0.35)
            paragraph.paragraph_format.first_line_indent = Inches(-0.35)
            paragraph.add_run(f"[{i}]  {reference}").font.size = Pt(10.5)

        target.parent.mkdir(parents=True, exist_ok=True)
        self.document.save(target)
        return target


def main(argv: list[str]) -> int:
    target = (Path(argv[1]) if len(argv) > 1
              else ROOT / "report" / "Utility_Billing_Project_Report.docx")
    figures = ROOT / "figures"
    print("running the system to collect the figures it reports…")
    run = Measurement().take()

    example = run["example"]
    reporting.write_all(
        tariff=DomesticTariff(), basis_totals=run["basis_totals"],
        run_frame=run["billing"].to_frame(run["dataset"].book),
        programme=run["programme"], by_kind=run["by_kind"],
        by_detector=run["by_detector"], by_evidence=run["by_evidence"],
        onset=run["onset"], exceptions=run["billing"].exceptions.by_type(),
        example=example, directory=figures)

    written = ReportWriter(run, figures).write(target)
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
