"""Command line: ``python -m ubill <command>``.

``bill``      run the billing engine over a generated book and show a bill
``screen``    run the revenue protection screen and print the inspection queue
``evaluate``  measure the screen against the injected tampering
``tariffs``   print the tariff book and the levy cascade
``figures``   regenerate every figure used by the project report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .billing import BillingRun
from .charges import ChargeBasis
from .detectors import standard_detectors
from .errors import BillingError
from .evaluation import ProtectionEvaluator
from .generator import SyntheticUtility
from .levies import statutory_cascade
from .revenue import RevenueProtectionEngine
from .tariffs import standard_book


def _dataset(args: argparse.Namespace):
    return SyntheticUtility(seed=args.seed, accounts=args.accounts,
                            months=args.months).generate()


def _screen(args: argparse.Namespace, dataset):
    panel = dataset.panel()
    engine = RevenueProtectionEngine(standard_detectors(),
                                     threshold=args.threshold)
    return panel, engine, engine.screen(panel)


def command_bill(args: argparse.Namespace) -> int:
    dataset = _dataset(args)
    run = BillingRun()
    result = run.run(dataset.book, dataset.periods[-1])
    print(dataset.summary())
    print(result.summary())
    print(f"every bill balances: {result.all_bills_balance()}")
    print()
    if result.bills:
        chosen = max(result.bills, key=lambda b: b.total.amount)
        print(chosen.render())
    if result.exceptions:
        print()
        print("exception register:", result.exceptions.by_type())
    return 0


def command_screen(args: argparse.Namespace) -> int:
    dataset = _dataset(args)
    panel, _, queue = _screen(args, dataset)
    print(dataset.summary())
    print(queue.summary())
    print()
    header = f"{'account':<12} {'score':>6} {'at risk':>16}  reasons"
    print(header)
    print("-" * len(header))
    for investigation in queue.top(args.limit):
        print(f"{investigation.account_no:<12} {float(investigation.score):>6.3f} "
              f"{str(investigation.revenue_at_risk):>16}  "
              f"{investigation.reasons[:90]}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    dataset = _dataset(args)
    panel, engine, queue = _screen(args, dataset)
    evaluator = ProtectionEvaluator(dataset)

    print(dataset.summary())
    print()
    print(evaluator.report(queue, panel, args.threshold))
    print()
    print(evaluator.programme_table(queue, panel).to_string(index=False))
    print()
    print(evaluator.by_kind(queue).to_string(index=False))
    print()
    print(evaluator.by_evidence(queue).to_string(index=False))
    print()
    print(evaluator.by_detector(engine, panel).to_string(index=False))

    onset = evaluator.onset_accuracy(queue)
    if not onset.empty:
        print()
        print(f"onset dating: median absolute error "
              f"{onset['absolute_error'].median():.0f} periods over "
              f"{len(onset)} accounts")
    missed = evaluator.missed(queue)
    if not missed.empty:
        print()
        print("not found:")
        print(missed.to_string(index=False))
    return 0


def command_tariffs(args: argparse.Namespace) -> int:
    book = standard_book()
    for tariff in book:
        print(f"{tariff}  (serves {tariff.serves} customers)")
        for line in tariff.describe():
            print(f"    {line}")
    print()
    cascade = statutory_cascade()
    print(f"Levy cascade: {cascade}")
    for line in cascade.describe():
        print(f"    {line}")
    return 0


def command_figures(args: argparse.Namespace) -> int:
    from . import reporting
    from .tariffs import DomesticTariff

    dataset = _dataset(args)
    panel, engine, queue = _screen(args, dataset)
    evaluator = ProtectionEvaluator(dataset)

    billing = BillingRun()
    result = billing.run(dataset.book, dataset.periods[-1])
    basis_totals: dict[str, float] = {}
    for bill in result.bills:
        for charge in bill:
            key = str(charge.basis)
            basis_totals[key] = basis_totals.get(key, 0.0) + float(charge.amount.amount)

    example = None
    onset = evaluator.onset_accuracy(queue)
    if not onset.empty:
        row = onset.iloc[0]
        account = row["account_no"]
        example = (panel.get(account), dataset.events.get(account),
                   int(row["estimated_period"]))

    written = reporting.write_all(
        tariff=DomesticTariff(),
        basis_totals=basis_totals,
        run_frame=result.to_frame(dataset.book),
        programme=evaluator.programme_table(queue, panel),
        by_kind=evaluator.by_kind(queue),
        by_detector=evaluator.by_detector(engine, panel),
        by_evidence=evaluator.by_evidence(queue),
        onset=onset,
        exceptions=result.exceptions.by_type(),
        example=example,
        directory=args.out)
    for path in written:
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ubill",
        description="Tariff-driven utility billing and consumption anomaly "
                    "detection.")
    parser.add_argument("--seed", type=int, default=20261012,
                        help="generator seed (default: %(default)s)")
    parser.add_argument("--accounts", type=int, default=600,
                        help="accounts to generate (default: %(default)s)")
    parser.add_argument("--months", type=int, default=30,
                        help="billing periods to generate (default: %(default)s)")
    parser.add_argument("--threshold", default="0.30",
                        help="inspection threshold in [0, 1] "
                             "(default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    bill = sub.add_parser("bill", help="run the billing engine")
    bill.set_defaults(handler=command_bill)

    screen = sub.add_parser("screen", help="produce the inspection queue")
    screen.add_argument("--limit", type=int, default=20,
                        help="rows to print (default: %(default)s)")
    screen.set_defaults(handler=command_screen)

    evaluate = sub.add_parser("evaluate",
                              help="measure the screen against injected tampering")
    evaluate.set_defaults(handler=command_evaluate)

    tariffs = sub.add_parser("tariffs", help="print the tariff book")
    tariffs.set_defaults(handler=command_tariffs)

    figures = sub.add_parser("figures", help="regenerate the report figures")
    figures.add_argument("--out", default="figures", help="output directory")
    figures.set_defaults(handler=command_figures)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except BillingError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
