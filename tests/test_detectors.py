"""The five detectors, the engine that fuses them, and the inspection queue.

Each detector is tested on a series built to contain its pattern and on one
built to contain nothing, because a detector that cannot stay quiet turns the
queue into a list of every account the utility has.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from ubill.detectors import standard_detectors
from ubill.detectors.base import (AnomalyDetector, DetectorScore,
                                  confidence_from)
from ubill.detectors.profile import (OwnHistoryDetector, SustainedDropDetector,
                                     ZeroConsumptionDetector)
from ubill.detectors.statistical import (PeerGroupDetector,
                                         SeasonalResidualDetector)
from ubill.domain import BillingPeriod, Customer, CustomerClass, Meter
from ubill.errors import InsufficientHistory
from ubill.history import ConsumptionHistory, ConsumptionPanel
from ubill.revenue import InspectionQueue, RevenueProtectionEngine
from ubill.units import Quantity

SEASON = (1.12, 1.15, 1.06, 0.92, 0.88, 0.94,
          1.02, 1.08, 0.97, 0.90, 0.89, 1.07)


def periods(count: int) -> list[BillingPeriod]:
    out, year, month = [], 2024, 1
    for _ in range(count):
        first = date(year, month, 1)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        out.append(BillingPeriod(first, date(year, month, 1) - timedelta(days=1)))
    return out


def history(values: list[float], account: str = "AB-000001",
            feeder: str = "F-01",
            customer_class: CustomerClass = CustomerClass.DOMESTIC
            ) -> ConsumptionHistory:
    customer = Customer(account, "Test Account", customer_class,
                        Meter(f"DM{account[-5:]}"), feeder=feeder)
    built = ConsumptionHistory(customer)
    for period, value in zip(periods(len(values)), values):
        built.add(period, Quantity.kwh(round(value * period.days, 2)))
    return built


def steady(count: int, level: float = 10.0) -> list[float]:
    """A level series with a little noise, so nothing is perfectly flat."""
    return [level * (1 + 0.03 * ((i % 5) - 2) / 2) for i in range(count)]


def seasonal(count: int, level: float = 10.0) -> list[float]:
    return [level * SEASON[i % 12] for i in range(count)]


class TestContract:
    def test_abstract_detector_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            AnomalyDetector()

    def test_a_detector_without_a_code_is_rejected(self):
        class Anonymous(AnomalyDetector):
            def _score(self, history, panel):
                return None

        with pytest.raises(ValueError, match="must declare a code"):
            Anonymous()

    def test_weight_must_be_positive(self):
        with pytest.raises(ValueError, match="must be positive"):
            OwnHistoryDetector(weight="0")

    def test_too_little_history_raises(self):
        with pytest.raises(InsufficientHistory):
            OwnHistoryDetector().score(history(steady(3)))

    def test_score_or_none_absorbs_that(self):
        assert OwnHistoryDetector().score_or_none(history(steady(3))) is None

    def test_the_standard_set_meets_the_proposed_minimum(self):
        assert len(standard_detectors()) >= 4

    def test_codes_are_distinct(self):
        codes = [d.code for d in standard_detectors()]
        assert len(codes) == len(set(codes))

    def test_a_score_outside_the_unit_interval_is_rejected(self):
        with pytest.raises(ValueError, match="outside"):
            DetectorScore("X", "AB-000001", Decimal("1.5"), "too sure")

    def test_evidence_is_handed_out_read_only(self):
        score = DetectorScore("X", "AB-000001", Decimal("0.5"), "r", {"a": 1})
        with pytest.raises(TypeError):
            score.view["a"] = 2


class TestConfidenceFrom:
    def test_below_quiet_is_zero(self):
        assert confidence_from(1, 2, 6) == 0

    def test_at_certain_is_one(self):
        assert confidence_from(6, 2, 6) == 1

    def test_scales_between(self):
        assert confidence_from(4, 2, 6) == Decimal("0.5")

    def test_works_downwards(self):
        assert confidence_from(0, 1, 0) == 1
        assert confidence_from(1, 1, 0) == 0

    def test_equal_bounds_are_rejected(self):
        with pytest.raises(ValueError):
            confidence_from(1, 2, 2)


class TestOwnHistory:
    def test_fires_on_a_sharp_recent_fall(self):
        series = steady(12) + [1.0]
        assert OwnHistoryDetector().score(history(series)) is not None

    def test_silent_on_a_steady_account(self):
        assert OwnHistoryDetector().score(history(steady(14))) is None

    def test_silent_on_a_rise(self):
        series = steady(12) + [30.0]
        assert OwnHistoryDetector().score(history(series)) is None

    def test_certain_z_must_exceed_quiet_z(self):
        with pytest.raises(ValueError, match="must exceed"):
            OwnHistoryDetector(quiet_z="5", certain_z="2")


class TestSustainedDrop:
    def test_finds_a_step_down_and_dates_it(self):
        series = steady(14, 10.0) + steady(12, 3.0)
        found = SustainedDropDetector().score(history(series))
        assert found is not None
        assert found.evidence["began_index"] == pytest.approx(14, abs=1)

    def test_finds_a_step_that_began_long_ago(self):
        """The case a fixed recent window cannot see."""
        series = steady(8, 10.0) + steady(20, 3.0)
        found = SustainedDropDetector().score(history(series))
        assert found is not None
        assert found.evidence["began_index"] == pytest.approx(8, abs=1)

    def test_silent_on_a_steady_account(self):
        assert SustainedDropDetector().score(history(steady(26))) is None

    def test_silent_on_a_dip_that_recovered(self):
        series = steady(10, 10.0) + steady(3, 3.0) + steady(13, 10.0)
        assert SustainedDropDetector().score(history(series)) is None

    def test_a_deeper_fall_scores_higher(self):
        detector = SustainedDropDetector()
        shallow = detector.score(history(steady(14, 10.0) + steady(12, 6.5)))
        deep = detector.score(history(steady(14, 10.0) + steady(12, 1.5)))
        assert deep.score > shallow.score

    def test_windows_must_be_sensible(self):
        with pytest.raises(ValueError, match="at least two periods"):
            SustainedDropDetector(recent=1)


class TestZeroConsumption:
    def test_fires_after_consecutive_zeros(self):
        series = steady(10, 12.0) + [0.0, 0.0, 0.0]
        found = ZeroConsumptionDetector().score(history(series))
        assert found is not None
        assert found.evidence["zero_periods"] == 3

    def test_silent_on_one_zero(self):
        series = steady(10, 12.0) + [0.0]
        assert ZeroConsumptionDetector().score(history(series)) is None

    def test_silent_on_an_account_that_never_registered(self):
        assert ZeroConsumptionDetector().score(history([0.0] * 12)) is None

    def test_more_zeros_score_higher(self):
        detector = ZeroConsumptionDetector()
        few = detector.score(history(steady(10, 12.0) + [0.0, 0.0]))
        many = detector.score(history(steady(10, 12.0) + [0.0] * 7))
        assert many.score > few.score


class TestSeasonalResidual:
    def test_silent_on_a_purely_seasonal_series(self):
        """A series that only follows the season has nothing unexplained."""
        assert SeasonalResidualDetector().score(history(seasonal(30))) is None

    def test_fires_on_a_fall_the_season_cannot_explain(self):
        series = seasonal(18) + [v * 0.35 for v in seasonal(12)[18 % 12:]] \
                 + [v * 0.35 for v in seasonal(12)[:12 - (18 % 12)]]
        found = SeasonalResidualDetector().score(history(series[:30]))
        assert found is not None
        assert found.evidence["season_explains"] < 0.5

    def test_needs_two_full_cycles(self):
        with pytest.raises(InsufficientHistory):
            SeasonalResidualDetector().score(history(seasonal(14)))

    def test_a_short_season_is_rejected(self):
        with pytest.raises(ValueError, match="at least two periods"):
            SeasonalResidualDetector(season=1)

    def test_the_fallback_matches_the_shape(self):
        """The hand-rolled decomposition must work when statsmodels cannot."""
        detector = SeasonalResidualDetector()
        series = history(seasonal(30)).series()
        component = detector._fallback_seasonal(series)
        assert component.size == series.size
        assert abs(float(component.mean())) < 1e-6


class TestPeerGroup:
    def _panel(self, odd_one_out: list[float] | None = None) -> ConsumptionPanel:
        panel = ConsumptionPanel()
        for i in range(1, 21):
            level = 8.0 + i * 0.4         # a legitimately wide spread
            panel.add(history(seasonal(24, level), account=f"AB-{i:06d}"))
        if odd_one_out is not None:
            panel.add(history(odd_one_out, account="ZZ-000099"))
        return panel

    def test_silent_without_a_panel(self):
        assert PeerGroupDetector().score(history(steady(24))) is None

    def test_silent_on_an_account_that_moved_with_its_peers(self):
        panel = self._panel()
        subject = panel.get("AB-000010")
        assert PeerGroupDetector().score(subject, panel) is None

    def test_fires_when_one_account_falls_and_its_peers_do_not(self):
        series = seasonal(12, 15.0) + [v * 0.3 for v in seasonal(12, 15.0)]
        panel = self._panel(series)
        found = PeerGroupDetector().score(panel.get("ZZ-000099"), panel)
        assert found is not None
        assert found.evidence["own_change"] < found.evidence["peer_change"]

    def test_silent_when_the_whole_feeder_falls(self):
        """A supply problem is not a tampering problem."""
        panel = ConsumptionPanel()
        for i in range(1, 21):
            series = seasonal(12, 10.0) + [v * 0.4 for v in seasonal(12, 10.0)]
            panel.add(history(series, account=f"AB-{i:06d}"))
        assert PeerGroupDetector().score(panel.get("AB-000010"), panel) is None

    def test_silent_on_too_small_a_cohort(self):
        panel = ConsumptionPanel()
        for i in range(1, 5):
            panel.add(history(seasonal(24), account=f"AB-{i:06d}"))
        assert PeerGroupDetector().score(panel.get("AB-000001"), panel) is None

    def test_at_least_two_clusters_are_required(self):
        with pytest.raises(ValueError, match="two clusters"):
            PeerGroupDetector(clusters=1)


class TestEngine:
    def test_requires_a_detector(self):
        with pytest.raises(ValueError, match="at least one detector"):
            RevenueProtectionEngine([])

    def test_rejects_duplicate_codes(self):
        with pytest.raises(ValueError, match="duplicate"):
            RevenueProtectionEngine([OwnHistoryDetector(), OwnHistoryDetector()])

    def test_threshold_must_be_a_proportion(self):
        with pytest.raises(ValueError, match="threshold"):
            RevenueProtectionEngine(standard_detectors(), threshold="1.4")

    def test_agreement_scores_higher_than_one_finding(self):
        engine = RevenueProtectionEngine(standard_detectors())
        one = engine.combine([DetectorScore("OWN_HISTORY", "A", Decimal("0.6"), "r")])
        two = engine.combine([
            DetectorScore("OWN_HISTORY", "A", Decimal("0.6"), "r"),
            DetectorScore("SUSTAINED_DROP", "A", Decimal("0.6"), "r")])
        assert two > one

    def test_the_combined_score_saturates_at_one(self):
        engine = RevenueProtectionEngine(standard_detectors())
        score = engine.combine([
            DetectorScore(d.code, "A", Decimal(1), "r")
            for d in standard_detectors()])
        assert score == Decimal(1)

    def test_an_account_with_nothing_wrong_is_not_investigated(self):
        engine = RevenueProtectionEngine(standard_detectors())
        assert engine.investigate(history(steady(26))) is None

    def test_a_clear_case_is_investigated_and_valued(self):
        engine = RevenueProtectionEngine(standard_detectors())
        found = engine.investigate(history(steady(14, 20.0) + steady(12, 2.0)))
        assert found is not None
        assert found.revenue_at_risk.is_positive()
        assert found.monthly_shortfall.value > 0

    def test_describe_lists_the_detectors(self):
        frame = RevenueProtectionEngine(standard_detectors()).describe()
        assert len(frame) == len(standard_detectors())

    def test_screens_a_whole_panel(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        assert isinstance(queue, InspectionQueue)
        assert len(queue) > 0


class TestInspectionQueue:
    def test_default_order_is_by_value_at_risk(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        risks = [float(i.revenue_at_risk.amount) for i in queue]
        assert risks == sorted(risks, reverse=True)

    def test_by_score_reorders(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        scores = [float(i.score) for i in queue.by_score()]
        assert scores == sorted(scores, reverse=True)

    def test_value_and_score_orderings_differ(self, panel):
        """The two orderings serve different ends and are not the same list."""
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        by_value = [i.account_no for i in queue]
        by_score = [i.account_no for i in queue.by_score()]
        assert by_value != by_score

    def test_feeder_filter_groups_a_day_of_work(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        feeder = queue.investigations[0].feeder
        assert all(i.feeder == feeder for i in queue.for_feeder(feeder))

    def test_total_at_risk_sums_the_queue(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        assert float(queue.total_at_risk.amount) == pytest.approx(
            sum(float(i.revenue_at_risk.amount) for i in queue))

    def test_frame_has_a_row_per_investigation(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        assert len(queue.to_frame()) == len(queue)

    def test_agreement_counts_cover_the_queue(self, panel):
        queue = RevenueProtectionEngine(standard_detectors()).screen(panel)
        assert sum(queue.agreement_counts().values()) == len(queue)
