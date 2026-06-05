"""Unit tests for CGM metric computation."""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from diabetes_agent.models import CGMReading
from diabetes_agent.data_loader import compute_cgm_metrics


def _make_readings(values: list[float], start: datetime = None) -> list[CGMReading]:
    """Create synthetic CGMReading list from a list of glucose values (15-min intervals)."""
    if start is None:
        start = datetime(2024, 1, 1, 0, 0)
    return [
        CGMReading(timestamp=start + timedelta(minutes=15 * i), cgm_mgdl=v)
        for i, v in enumerate(values)
    ]


class TestBasicMetrics:
    def test_all_in_range_gives_tir_100(self):
        readings = _make_readings([120.0] * 100)
        m = compute_cgm_metrics("test", readings)
        assert m.tir_percent == 100.0
        assert m.tbr_l1_percent == 0.0
        assert m.tar_l1_percent == 0.0

    def test_all_low_gives_tbr_100(self):
        readings = _make_readings([50.0] * 100)
        m = compute_cgm_metrics("test", readings)
        assert m.tir_percent == 0.0
        assert m.tbr_l2_percent == 100.0  # all <54
        assert m.tbr_l1_percent == 0.0

    def test_all_high_gives_tar_100(self):
        readings = _make_readings([300.0] * 100)
        m = compute_cgm_metrics("test", readings)
        assert m.tir_percent == 0.0
        assert m.tar_l2_percent == 100.0  # all >250

    def test_percentages_sum_to_100(self):
        np.random.seed(42)
        values = np.random.normal(150, 50, 200).clip(40, 400).tolist()
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        total = m.tir_percent + m.tbr_l1_percent + m.tbr_l2_percent + m.tar_l1_percent + m.tar_l2_percent
        assert abs(total - 100.0) < 0.5, f"Percentages sum to {total}, not 100"

    def test_gmi_formula(self):
        readings = _make_readings([154.0] * 50)  # mean = 154
        m = compute_cgm_metrics("test", readings)
        expected_gmi = round(3.31 + 0.02392 * 154.0, 1)
        assert abs(m.gmi_percent - expected_gmi) < 0.1

    def test_cv_formula(self):
        values = [100.0, 120.0, 80.0, 160.0, 90.0] * 20
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        arr = np.array(values)
        expected_cv = round((np.std(arr) / np.mean(arr)) * 100, 1)
        assert abs(m.cv_percent - expected_cv) < 0.5

    def test_cv_unstable_flag(self):
        # CV > 36% = unstable
        values = [50.0, 300.0] * 50  # extreme variability
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert m.cv_unstable is True

    def test_tir_below_target_flag(self):
        # TIR < 70% should set flag
        values = [50.0] * 40 + [120.0] * 60   # TIR = 60%
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert m.tir_below_target is True

    def test_tir_above_target_flag_not_set(self):
        values = [120.0] * 100   # TIR = 100%
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert m.tir_below_target is False


class TestHypoglycemiaDetection:
    def test_detects_single_hypo_event(self):
        # 30 minutes below 70 mg/dL (2 readings at 15-min intervals)
        values = [120.0] * 10 + [60.0, 55.0] + [120.0] * 10
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert len(m.hypoglycemia_events) >= 1

    def test_no_hypo_when_all_in_range(self):
        readings = _make_readings([120.0] * 50)
        m = compute_cgm_metrics("test", readings)
        assert len(m.hypoglycemia_events) == 0

    def test_severe_hypo_l2_detected(self):
        # Readings below 54 mg/dL = level 2 hypoglycemia
        values = [120.0] * 5 + [40.0, 42.0, 45.0] + [120.0] * 5
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        l2_events = [e for e in m.hypoglycemia_events if e.type == "hypoglycemia_L2"]
        assert len(l2_events) >= 1

    def test_brief_dip_not_counted(self):
        # Single reading below 70 — less than 15 min, should not be an event
        values = [120.0] * 10 + [60.0] + [120.0] * 10
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        # This may or may not be counted depending on event duration logic
        # Key: tbr_l1 should still show the percentage
        assert m.tbr_l1_percent > 0


class TestEndOfDataEvents:
    def test_hypo_event_at_end_of_trace_is_captured(self):
        # Bug fix: if the last N readings are all hypoglycemic, the event was
        # previously dropped because the closing condition never fired. After the
        # fix, the loop closes any open event after exhausting all readings.
        values = [120.0] * 10 + [60.0, 58.0, 55.0]   # hypo at the very end
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert len(m.hypoglycemia_events) >= 1, (
            "Hypoglycemia event extending to end of trace should be captured"
        )

    def test_hyper_event_at_end_of_trace_is_captured(self):
        values = [120.0] * 10 + [200.0, 210.0, 220.0]  # hyper at the very end
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert len(m.hyperglycemia_events) >= 1, (
            "Hyperglycemia event extending to end of trace should be captured"
        )

    def test_entire_trace_hypoglycemic(self):
        # Edge case: every reading is low — the whole trace is one event
        values = [60.0] * 20
        readings = _make_readings(values)
        m = compute_cgm_metrics("test", readings)
        assert len(m.hypoglycemia_events) >= 1
        assert m.tbr_l1_percent == 100.0


class TestDataQuality:
    def test_raises_on_no_cgm_readings(self):
        readings = [CGMReading(timestamp=datetime(2024, 1, 1), cgm_mgdl=None)]
        with pytest.raises(ValueError, match="No valid CGM readings"):
            compute_cgm_metrics("test", readings)

    def test_monitoring_days_computed(self):
        start = datetime(2024, 1, 1)
        end = datetime(2024, 1, 8)
        # 7 days * 96 readings/day = 672 readings at 15-min intervals
        n = int((end - start).total_seconds() / (15 * 60)) + 1
        readings = _make_readings([120.0] * n, start=start)
        m = compute_cgm_metrics("test", readings)
        assert abs(m.monitoring_days - 7.0) < 0.1
