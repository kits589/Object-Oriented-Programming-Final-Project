"""The detector set.

:func:`standard_detectors` is the only place that names the concrete
detectors. The engine, the dashboard and the tests all take whatever list
they are given, so a fifth test reaches the inspection queue by being written
and added here.
"""
from __future__ import annotations

from .base import AnomalyDetector, DetectorScore, confidence_from
from .profile import (OwnHistoryDetector, SustainedDropDetector,
                      ZeroConsumptionDetector)
from .statistical import PeerGroupDetector, SeasonalResidualDetector

__all__ = [
    "AnomalyDetector", "DetectorScore", "confidence_from",
    "OwnHistoryDetector", "SustainedDropDetector", "ZeroConsumptionDetector",
    "SeasonalResidualDetector", "PeerGroupDetector", "standard_detectors",
]


def standard_detectors() -> list[AnomalyDetector]:
    """The five tests a standard revenue protection screen applies."""
    return [
        ZeroConsumptionDetector(),
        SustainedDropDetector(),
        OwnHistoryDetector(),
        SeasonalResidualDetector(),
        PeerGroupDetector(),
    ]
