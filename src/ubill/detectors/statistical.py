"""The two detectors that need more than arithmetic.

Seasonal decomposition separates what a series does every year from what it
is doing now, which matters because East African consumption has a real
seasonal shape — dry-season pumping and lighting load are not constant — and
a detector that does not account for it reports the dry season as fraud every
year.

Peer comparison asks a different question entirely: not whether an account has
changed, but whether it is unlike the accounts it ought to resemble. It is the
only test here that can catch an installation that was tampered with before
the data begins, because such an account has no earlier honest period to be
compared against.
"""
from __future__ import annotations

import statistics
import warnings
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from ..history import ConsumptionHistory, ConsumptionPanel
from .base import AnomalyDetector, DetectorScore, confidence_from


class SeasonalResidualDetector(AnomalyDetector):
    """Flags a fall that survives removing the account's seasonal shape.

    Uses STL [1], which separates a series into trend, season and remainder
    by repeated local regression.

    The first version of this scored the *remainder* and was wrong every time
    it fired — twenty-odd accounts, no tampering among them. The reason is a
    property of the method rather than a mistake in using it: STL's trend
    component is designed to follow a change in level, so a meter that has
    been under-registering since March is absorbed into the trend and never
    reaches the remainder at all. Scoring the remainder finds one-month dips,
    which are late reads.

    So the seasonal component is used for what it is good for — removing the
    shape — and the test is then applied to the deseasonalised level. That is
    what makes this detector different from the one that works on raw
    consumption: interference timed to begin at the seasonal trough, where a
    raw fall is indistinguishable from the wet season, is exactly the case
    this one is here to catch.
    """

    code = "SEASONAL_RESIDUAL"
    name = "Fall unexplained by the account's seasonal shape"
    needs_periods = 24

    def __init__(self, season: int = 12, window: int = 6, baseline: int = 6,
                 quiet_fall: str = "0.28", certain_fall: str = "0.70",
                 weight: Decimal | str = "1.1") -> None:
        super().__init__(weight)
        if season < 2:
            raise ValueError("SEASONAL_RESIDUAL: a season is at least two periods")
        if window < 2 or baseline < 2:
            raise ValueError("SEASONAL_RESIDUAL: each window needs two periods")
        self.season = season
        self.window = window
        self.baseline = baseline
        self.quiet_fall = Decimal(quiet_fall)
        self.certain_fall = Decimal(certain_fall)
        self.needs_periods = max(self.needs_periods, season * 2,
                                 window + baseline)

    def _seasonal_component(self, series: pd.Series) -> np.ndarray | None:
        """The repeating shape, which is what gets subtracted."""
        try:
            from statsmodels.tsa.seasonal import STL
        except ImportError:                       # pragma: no cover
            return self._fallback_seasonal(series)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = STL(series.to_numpy(dtype=float), period=self.season,
                             robust=True).fit()
            return np.asarray(result.seasonal, dtype=float)
        except ValueError:
            return self._fallback_seasonal(series)

    def _fallback_seasonal(self, series: pd.Series) -> np.ndarray:
        """Seasonal means computed by hand, where STL cannot run.

        Cruder than STL and good enough to keep the detector working rather
        than silently absent, which matters because a detector that vanishes
        when a dependency is missing is a gap nobody notices.
        """
        values = series.to_numpy(dtype=float)
        position = np.arange(values.size) % self.season
        means = np.array([values[position == i].mean()
                          for i in range(self.season)])
        return means[position] - values.mean()

    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        series = history.series()
        if series.size < self.needs_periods or series.to_numpy().std() == 0:
            return None
        seasonal = self._seasonal_component(series)
        if seasonal is None or seasonal.size != series.size:
            return None

        adjusted = series.to_numpy(dtype=float) - seasonal
        before = float(adjusted[:self.baseline].mean())
        after = float(adjusted[-self.window:].mean())
        if before <= 0 or after >= before:
            return None
        fall = (before - after) / before
        if Decimal(str(fall)) < self.quiet_fall:
            return None

        # How much of the raw fall the season accounts for. Where the season
        # explains most of it there is nothing here; where it explains little,
        # the fall is in the installation rather than in the weather.
        raw = series.to_numpy(dtype=float)
        raw_fall = ((raw[:self.baseline].mean() - raw[-self.window:].mean())
                    / raw[:self.baseline].mean()) if raw[:self.baseline].mean() > 0 else 0.0
        explained = max(0.0, 1.0 - (fall / raw_fall)) if raw_fall > 0 else 0.0

        return self.finding(
            history, confidence_from(fall, self.quiet_fall, self.certain_fall),
            f"{fall:.0%} below its opening level once the seasonal shape is "
            f"removed; season explains only {explained:.0%} of the raw fall",
            adjusted_fall=round(fall, 4), raw_fall=round(raw_fall, 4),
            season_explains=round(explained, 3), season=self.season,
            before_adjusted=round(before, 2), after_adjusted=round(after, 2))

    def settings(self) -> dict[str, Any]:
        return super().settings() | {
            "season": self.season, "window": self.window,
            "baseline": self.baseline, "quiet_fall": str(self.quiet_fall),
            "certain_fall": str(self.certain_fall)}


class PeerGroupDetector(AnomalyDetector):
    """Flags an account whose consumption fell when its peers' did not.

    Comparing levels directly does not work, and the reason is instructive: a
    domestic book spans two orders of magnitude legitimately, so the accounts
    at the bottom of any cohort are mostly small households rather than
    tampered ones. A first version of this detector flagged them and was
    almost entirely wrong.

    What is comparable is not the level but the *change* in it. Each account's
    recent level is expressed as a ratio to its own earlier level, and that
    ratio is compared with the same ratio for its peers over the same
    calendar window. An account that halved while its peers held steady is
    the finding; a whole feeder falling together is a dry season or an
    outage, and this detector stays silent on it — which is exactly what
    separates it from the detectors that see only one account.

    Peers are chosen by clustering normalised consumption shapes within a
    class and feeder, so the comparison is against accounts that use power
    the same way, not against a class average no customer resembles.
    """

    code = "PEER_GROUP"
    name = "Fell when comparable accounts did not"
    needs_periods = 12

    def __init__(self, window: int = 6, baseline: int = 6, clusters: int = 4,
                 minimum_cohort: int = 12, quiet_ratio: str = "0.72",
                 certain_ratio: str = "0.20",
                 weight: Decimal | str = "1.0", random_state: int = 11) -> None:
        super().__init__(weight)
        if clusters < 2:
            raise ValueError("PEER_GROUP: at least two clusters are needed")
        if window < 2 or baseline < 2:
            raise ValueError("PEER_GROUP: each window needs at least two periods")
        self.window = window
        self.baseline = baseline
        self.clusters = clusters
        self.minimum_cohort = minimum_cohort
        self.quiet_ratio = Decimal(quiet_ratio)
        self.certain_ratio = Decimal(certain_ratio)
        self.random_state = random_state
        self.needs_periods = max(self.needs_periods, window + baseline)
        self._cache: dict[tuple[str, str], dict[str, int]] = {}

    def _peer_labels(self, cohort: list[ConsumptionHistory],
                     panel: ConsumptionPanel) -> dict[str, int]:
        """Cluster a cohort's shapes once and reuse the labels.

        The cohort is the same for every account in a class and feeder, so
        clustering per account would repeat identical work thousands of
        times over a book of any size.
        """
        if not cohort:
            return {}
        key = (cohort[0].customer_class.value, cohort[0].customer.feeder)
        if key in self._cache:
            return self._cache[key]

        matrix, accounts = panel.matrix(cohort, self.window)
        if matrix.shape[0] < self.minimum_cohort:
            self._cache[key] = {}
            return {}
        from sklearn.cluster import KMeans

        clusters = min(self.clusters, matrix.shape[0] // 3) or 1
        with warnings.catch_warnings():
            # A cohort can hold fewer distinct shapes than clusters asked
            # for, which sklearn warns about and which is harmless here: the
            # labels are only used to pick peers, and fewer groups simply
            # means a wider comparison.
            warnings.simplefilter("ignore")
            labels = KMeans(n_clusters=clusters, n_init=10,
                            random_state=self.random_state).fit_predict(matrix)
        mapping = dict(zip(accounts, (int(l) for l in labels)))
        self._cache[key] = mapping
        return mapping

    def _change_ratio(self, history: ConsumptionHistory) -> Decimal | None:
        """Recent level as a proportion of this account's earliest level.

        The baseline is the opening window of the series rather than the one
        immediately before the recent window. Tampering that began two years
        ago sits inside both of two adjacent windows and cancels out of the
        comparison entirely, which is the same blindness the level detector
        had to be rewritten to avoid. Anchoring the baseline at the start
        means any shift anywhere in the series is visible, and the peer
        median over the identical span is what removes the drift that an
        anchored comparison would otherwise pick up.
        """
        daily = history.daily()
        if len(daily) < self.window + self.baseline:
            return None
        earlier = daily[:self.baseline]
        recent = daily[-self.window:]
        before = sum(earlier) / len(earlier)
        if before <= 0:
            return None
        return (sum(recent) / len(recent)) / before

    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        if panel is None:
            return None
        cohort = panel.cohort_of(history)
        if len(cohort) < self.minimum_cohort:
            return None

        labels = self._peer_labels([history, *cohort], panel)
        own_label = labels.get(history.account_no)
        peers = [h for h in cohort
                 if own_label is not None and labels.get(h.account_no) == own_label]
        if len(peers) < 4:
            peers = cohort        # fall back to the whole cohort

        own_change = self._change_ratio(history)
        peer_changes = [self._change_ratio(h) for h in peers]
        peer_changes = [c for c in peer_changes if c is not None and c > 0]
        if own_change is None or len(peer_changes) < 4:
            return None
        peer_change = statistics.median(peer_changes)
        if peer_change <= 0:
            return None

        relative = own_change / peer_change
        if relative >= self.quiet_ratio:
            return None
        own_recent = history.mean_daily(self.window)
        peer_recent = statistics.median(
            [h.mean_daily(self.window) for h in peers
             if h.mean_daily(self.window) is not None])
        return self.finding(
            history, confidence_from(relative, self.quiet_ratio,
                                     self.certain_ratio),
            f"fell to {own_change:.0%} of its own earlier level while "
            f"{len(peers)} comparable accounts on feeder "
            f"{history.customer.feeder} held at {peer_change:.0%}",
            relative=float(relative), own_change=float(own_change),
            peer_change=float(peer_change), peers=len(peers),
            own_daily=float(own_recent or 0),
            peer_median_daily=float(peer_recent or 0),
            clustered=own_label is not None)

    def settings(self) -> dict[str, Any]:
        return super().settings() | {
            "window": self.window, "baseline": self.baseline,
            "clusters": self.clusters,
            "minimum_cohort": self.minimum_cohort,
            "quiet_ratio": str(self.quiet_ratio),
            "certain_ratio": str(self.certain_ratio)}
