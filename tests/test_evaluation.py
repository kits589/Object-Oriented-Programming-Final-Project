"""The generator and the evaluator.

Both are measuring instruments. A generator that quietly produced no tampering,
or an evaluator that scored any screen as excellent, would leave every result
in the report meaningless while every other test still passed, so both are
tested as instruments rather than as conveniences.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from ubill.billing import BillingRun
from ubill.detectors import standard_detectors
from ubill.evaluation import ProtectionEvaluator, ScreenResult
from ubill.generator import SyntheticUtility, Tampering
from ubill.revenue import RevenueProtectionEngine


@pytest.fixture(scope="session")
def screened(dataset, panel):
    """One screen of the generated book, shared across the evaluator tests."""
    engine = RevenueProtectionEngine(standard_detectors(), threshold="0.25")
    return engine, engine.screen(panel)


class TestGeneratorContract:
    def test_is_deterministic_for_a_seed(self):
        first = SyntheticUtility(seed=3, accounts=60, months=18).generate()
        second = SyntheticUtility(seed=3, accounts=60, months=18).generate()
        assert first.events.keys() == second.events.keys()
        assert [c.account_no for c in first.book] == \
               [c.account_no for c in second.book]

    def test_different_seeds_differ(self):
        first = SyntheticUtility(seed=1, accounts=60, months=18).generate()
        second = SyntheticUtility(seed=2, accounts=60, months=18).generate()
        assert first.events.keys() != second.events.keys()

    def test_rejects_too_few_accounts_for_peer_groups(self):
        with pytest.raises(ValueError, match="at least 40 accounts"):
            SyntheticUtility(accounts=10)

    def test_rejects_too_short_a_series_for_a_season(self):
        with pytest.raises(ValueError, match="at least 12 months"):
            SyntheticUtility(months=6)

    def test_rejects_an_impossible_tamper_rate(self):
        with pytest.raises(ValueError, match="tamper_rate"):
            SyntheticUtility(tamper_rate=0.8)


class TestGeneratedData:
    def test_tampering_is_present_but_rare(self, dataset):
        rate = len(dataset.events) / len(dataset.book)
        assert 0 < rate < 0.12

    def test_every_pattern_appears(self, dataset):
        assert set(dataset.kind_counts()) == {k.value for k in Tampering}

    def test_labels_point_at_real_accounts(self, dataset):
        assert set(dataset.events) <= {c.account_no for c in dataset.book}

    def test_prepaid_accounts_are_never_tampered(self, dataset):
        """They pay in advance; there is no arrears meter to interfere with."""
        for account_no in dataset.events:
            assert not dataset.book.get(account_no).is_prepaid

    def test_readings_were_posted_for_every_account(self, dataset):
        assert all(len(dataset.book.register_for(c.account_no)) > 1
                   for c in dataset.book)

    def test_the_period_contains_rollovers_and_missed_reads(self, dataset):
        assert dataset.rollovers
        assert dataset.missed_reads

    def test_a_rollover_is_still_billable(self, dataset):
        """The generated rollovers must not break the billing chain."""
        account_no = dataset.rollovers[0]
        register = dataset.book.register_for(account_no)
        billed = register.history(list(dataset.periods))
        assert len(billed) > len(dataset.periods) // 2

    def test_the_panel_is_derived_through_the_registers(self, dataset, panel):
        assert len(panel) > 0
        assert len(panel) <= len(dataset.book)

    def test_tampered_accounts_register_less_than_the_truth(self, dataset):
        for account_no, event in dataset.events.items():
            if event.kind is Tampering.DEAD_METER:
                continue
            assert 0 < event.share_registered < 1

    def test_the_book_can_be_billed(self, dataset):
        result = BillingRun().run(dataset.book, dataset.periods[-1])
        assert result.billed > 0
        assert result.all_bills_balance()

    def test_frame_carries_the_labels(self, dataset):
        frame = dataset.to_frame()
        assert len(frame) == len(dataset.book)
        assert frame["label"].ne("").sum() == len(dataset.events)


class TestScreenResult:
    def test_derived_measures(self):
        result = ScreenResult(Decimal("0.3"), caught=12, false_alarms=8,
                              missed=4, correctly_passed=376)
        assert result.precision == 0.6
        assert result.recall == 0.75
        assert result.accounts == 400
        assert result.inspection_rate == 0.05

    def test_no_flags_means_zero_precision_not_a_crash(self):
        assert ScreenResult(Decimal(1), 0, 0, 5, 95).precision == 0.0

    def test_no_tampering_means_zero_recall_not_a_crash(self):
        assert ScreenResult(Decimal(0), 0, 10, 0, 90).recall == 0.0


class TestEvaluator:
    def test_requires_injected_tampering(self, dataset):
        empty = SyntheticUtility(seed=1, accounts=60, months=18).generate()
        object.__setattr__(empty, "events", {})
        with pytest.raises(ValueError, match="no injected tampering"):
            ProtectionEvaluator(empty)

    def test_counts_add_up_to_the_book(self, dataset, panel, screened):
        _, queue = screened
        result = ProtectionEvaluator(dataset).assess(queue, panel, "0.3")
        assert result.accounts == len(panel)

    def test_recall_falls_as_the_threshold_rises(self, dataset, panel, screened):
        _, queue = screened
        evaluator = ProtectionEvaluator(dataset)
        recalls = [evaluator.assess(queue, panel, t).recall
                   for t in ("0.1", "0.3", "0.5", "0.7", "0.9")]
        assert recalls == sorted(recalls, reverse=True)

    def test_the_screen_beats_random_selection(self, dataset, panel, screened):
        _, queue = screened
        evaluator = ProtectionEvaluator(dataset)
        assert evaluator.precision_at(queue, 10, by_value=False) > \
               evaluator.base_rate(panel)

    def test_precision_at_requires_a_visit(self, dataset, screened):
        _, queue = screened
        with pytest.raises(ValueError, match="at least one visit"):
            ProtectionEvaluator(dataset).precision_at(queue, 0)

    def test_programme_table_reports_both_orderings(self, dataset, panel,
                                                    screened):
        _, queue = screened
        frame = ProtectionEvaluator(dataset).programme_table(queue, panel)
        assert {"precision_by_score", "precision_by_value", "recall",
                "lift"} <= set(frame.columns)

    def test_by_kind_covers_every_injected_pattern(self, dataset, screened):
        _, queue = screened
        frame = ProtectionEvaluator(dataset).by_kind(queue)
        assert set(frame["kind"]) == set(dataset.kind_counts())
        assert frame["injected"].sum() == len(dataset.events)

    def test_by_evidence_accounts_for_every_event(self, dataset, screened):
        _, queue = screened
        frame = ProtectionEvaluator(dataset).by_evidence(queue)
        assert frame["injected"].sum() == len(dataset.events)

    def test_recall_improves_with_evidence(self, dataset, screened):
        """Detection is a function of how long the interference has run."""
        _, queue = screened
        frame = ProtectionEvaluator(dataset).by_evidence(queue)
        longest = frame.iloc[-1]
        shortest = frame.iloc[0]
        assert longest["recall"] >= shortest["recall"]

    def test_by_detector_precision_never_exceeds_one(self, dataset, panel,
                                                     screened):
        engine, _ = screened
        frame = ProtectionEvaluator(dataset).by_detector(engine, panel)
        assert (frame["precision"] <= 1.0).all()
        assert (frame["true_positives"] <= frame["fired"]).all()

    def test_every_detector_beats_the_base_rate(self, dataset, panel, screened):
        """A detector firing at the base rate is contributing noise."""
        engine, _ = screened
        frame = ProtectionEvaluator(dataset).by_detector(engine, panel)
        assert (frame["lift"] > 1.0).all()

    def test_onset_dating_is_close_to_the_truth(self, dataset, screened):
        _, queue = screened
        onset = ProtectionEvaluator(dataset).onset_accuracy(queue)
        assert not onset.empty
        assert onset["absolute_error"].median() <= 2

    def test_missed_accounts_are_the_ones_not_flagged(self, dataset, screened):
        _, queue = screened
        missed = ProtectionEvaluator(dataset).missed(queue)
        flagged = {i.account_no for i in queue}
        if not missed.empty:
            assert not set(missed["account_no"]) & flagged

    def test_report_names_the_programme(self, dataset, panel, screened):
        _, queue = screened
        assert "precision in 10 visits" in \
               ProtectionEvaluator(dataset).report(queue, panel)
