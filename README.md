# A tariff-driven utility billing and consumption anomaly detection system

**Student:** Ariho Justus · 
**Registration Number:** S25M19/043 ·
**Access Number:** B35874
**Programme:** MSc. Data Science and Analytics ·
**Course:** CSC8101 Object-Oriented Programming

Two problems, one domain. The billing half assembles itemised bills in which
every charge records the basis it was computed on, so the question an auditor
actually asks — *what was this charge levied against* — is answered by the data
rather than by the order of statements in the code. The revenue protection
half scores each account for suspected tampering and produces an inspection
queue ordered by the revenue at stake.

## What it does

| Stage | Module | Summary |
|---|---|---|
| Measure | `units.py`, `money.py` | Quantities carry their unit; a rate applied to the wrong unit raises. Rates stay exact; a charge rounds once. |
| Record | `domain.py` | Readings become consumption through a register that handles rollover and refuses to mistake tampering for one. |
| Bill | `charges.py`, `tariffs/`, `levies.py`, `billing.py` | Four tariff structures behind one contract; statutory levies applied in a declared order, each on its own base. |
| Screen | `history.py`, `detectors/`, `revenue.py` | Five detectors behind one contract, fused and ranked by value at risk. |
| Measure again | `generator.py`, `evaluation.py` | A book with known tampering in it, and precision, recall and lift against it. |

## Results

Measured on a generated book of 600 accounts over 30 monthly periods, into
which 27 tampering events (4.5% of the book) were injected across five
patterns, alongside 318 missed meter reads and 5 genuine register rollovers.

| Measure | Value |
|---|---|
| Precision / recall at threshold 0.30 | 71.9% / 85.2% |
| Precision in the first 20 inspections | 95% |
| Lift over random selection | 21× |
| Recall where interference has run 13+ periods | 94% |
| Dating of the onset | median absolute error **0 periods** |
| Every bill's items sum to its total | Holds, asserted as a property-based test |
| No tariff produces a negative charge | Holds, asserted as a property-based test |

Detection is a function of evidence. An account interfered with two periods
before the screen has supplied almost none, and the one pattern the system
only half catches — a slowed register still passing 70% of consumption — is
the subtlest by construction. Both are reported rather than averaged away.

## Repository layout

```
├── src/ubill/
│   ├── units.py            Quantity and Unit; kWh, kVA and days cannot mix
│   ├── money.py            Money (exact, rounds once) and Rate (stays exact)
│   ├── errors.py           survivable faults vs run-stopping defects
│   ├── domain.py           Customer, Meter, ReadingRegister, rollover handling
│   ├── charges.py          Charge (with its basis) and Bill (derives its total)
│   ├── tariffs/
│   │   ├── base.py         the abstract Tariff and the BandedSchedule
│   │   └── schedules.py    Domestic, Commercial, Industrial, Prepaid
│   ├── levies.py           the abstract Levy and the ordered cascade
│   ├── billing.py          BillingRun; one process over every class
│   ├── history.py          ConsumptionHistory and ConsumptionPanel
│   ├── detectors/
│   │   ├── base.py         the abstract AnomalyDetector
│   │   ├── profile.py      own history, sustained drop, zero consumption
│   │   └── statistical.py  seasonal residual (STL), peer group (KMeans)
│   ├── revenue.py          the engine and the InspectionQueue
│   ├── generator.py        a book with known tampering, as readings
│   ├── evaluation.py       precision, recall, lift, onset dating
│   ├── reporting.py        the report figures
│   └── cli.py              python -m ubill
├── app/dashboard.py        Streamlit dashboard for billing and inspection staff
├── tests/                  pytest suites (232 tests)
├── figures/                generated figures and dashboard screenshots
└── report/                 the project report
```

## Design notes

**Abstraction.** `Tariff`, `AnomalyDetector` and `Levy` are abstract base
classes declaring one method each and holding no domain arithmetic. Each has a
template-method implementation that performs the checks common to every
subclass — that a tariff serves this customer's class, that a detector has
enough history, that a levy's base exists — so a subclass writes only what
differs.

**Inheritance.** Four tariff structures and five detectors inherit those
contracts. `PercentageLevy` sits between `Levy` and the three levies expressed
as a percentage, because three of the four share arithmetic that belongs in
one place.

**Polymorphism.** `BillingRun` iterates a customer book in which every account
holds a different tariff subtype and calls one method on each. It never names
a concrete tariff. A fifth structure changes nothing in that file.

**Encapsulation.** `Quantity` refuses floats and negatives; `Money` quantises
to whole shillings while `Rate` keeps its published precision until a charge
is struck; `ReadingRegister` handles register rollover internally and raises
when a fall is too large to be one. `Bill` never stores its total — it is
derived from the line items, which makes the invariant true by construction.

**Composition.** A `Bill` is composed of `Charge` objects. A stepped tariff
*has* a `BandedSchedule` rather than *being* one, so two tariffs with different
structures can share a schedule. `BillingRun` owns a `TariffBook` and a
`LevyCascade` and is neither.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip install -e .                # the package lives under src/, so install it to import it
```

## Running it

```bash
python -m ubill tariffs     # the tariff book and the levy cascade
python -m ubill bill        # run the billing engine and show a bill
python -m ubill screen      # the inspection queue
python -m ubill evaluate    # measured against the injected tampering
python -m ubill figures     # regenerate every figure in the report

streamlit run app/dashboard.py
```

## Tests

```bash
python -m pytest            # 232 tests
```

Four of them are property-based, written with Hypothesis, and assert the
invariants the billing engine rests on: that a bill's line items always sum
exactly to its total, that no tariff can produce a negative charge, that the
band split conserves the consumption it divides, and that a stepped tariff is
monotonic — more consumption never costs less.

## Scope

In scope, as proposed: a customer and meter register; reading ingestion with
validation; a tariff engine supporting no fewer than four classes and
producing itemised charges; bill generation; four anomaly detectors covering
own-history deviation, seasonal residual, peer comparison and sustained drop
(a fifth, zero consumption, was added); a synthetic generator injecting known
tampering so detection is measured rather than asserted; an operational
dashboard; a test suite and documentation.

Out of scope: payment capture and receipting; prepaid vending integration;
geographic information and network topology; live meter telemetry; a customer
self-service portal.

## References

1. R. B. Cleveland, W. S. Cleveland, J. E. McRae, and I. Terpenning, "STL: A
   Seasonal-Trend Decomposition Procedure Based on Loess," *Journal of
   Official Statistics*, vol. 6, no. 1, pp. 3–73, 1990.
2. E. Gamma, R. Helm, R. Johnson, and J. Vlissides, *Design Patterns: Elements
   of Reusable Object-Oriented Software*. Reading, MA, USA: Addison-Wesley, 1994.
3. M. Fowler, *Patterns of Enterprise Application Architecture*. Boston, MA,
   USA: Addison-Wesley, 2002.
4. F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *Proc. 8th
   IEEE Int. Conf. Data Mining*, Pisa, Italy, 2008, pp. 413–422.
