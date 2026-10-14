"""qpe_health: the daily read-back, alarm and mirror over the QPE archive."""

from __future__ import annotations

import datetime as dt
import pathlib
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tools import qpe_health as qh  # noqa: E402

RADARS = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"]
DAY = dt.date(2026, 10, 13)


def _make_day(root: pathlib.Path, day: dt.date, n: np.ndarray, mask: np.ndarray | None,
              final: np.ndarray | None = None) -> pathlib.Path:
    import zarr
    path = root / f"{day:%Y/%m}" / f"{day:%d}.zarr"
    path.parent.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(str(path), mode="a")
    g.attrs["radars"] = RADARS
    present = (n > 0).astype("uint8")
    for name, val in (("present", present), ("n_radars", n.astype("uint8"))):
        g.create_array(name, shape=(288,), dtype="uint8", fill_value=0)[:] = val
    if mask is not None:
        g.create_array("radar_mask", shape=(288,), dtype="uint8", fill_value=0)[:] = mask
    if final is not None:
        g.create_array("final", shape=(288,), dtype="uint8", fill_value=0)[:] = final
    g.create_array("rate", shape=(288, 4, 4), dtype="float16", chunks=(12, 4, 4),
                   fill_value=np.nan)[:] = 1.0
    g.create_array("quality", shape=(288, 4, 4), dtype="uint8", chunks=(12, 4, 4),
                   fill_value=0)[:] = 100
    return path


def test_full_day_reports_every_radar_at_100_percent(tmp_path):
    _make_day(tmp_path, DAY, np.full(288, 8), np.full(288, 0xFF), np.ones(288))
    rep = qh.day_report(DAY, tmp_path)
    assert rep["status"] == "ok"
    assert rep["slots_full"] == 288 and rep["slots_final"] == 288
    assert all(m["contributed_pct"] == 100.0 and m["longest_gap_min"] == 0
               for m in rep["radars"].values())


def test_dropped_radar_is_reported_with_its_gap(tmp_path):
    mask = np.full(288, 0xFF)
    mask[100:124] &= ~(1 << 5)                  # r5 gone for 2 h
    n = np.where(np.arange(288) >= 100, 8, 8)
    n[100:124] = 7
    _make_day(tmp_path, DAY, n, mask)
    rep = qh.day_report(DAY, tmp_path)
    assert rep["radars"]["r5"]["longest_gap_min"] == 120
    problems = qh.evaluate([{"day": "today", "status": "ok", "slots_full": 288,
                             "slots_present": 288, "radars": {}}, rep], 0.9, 60)
    assert any("r5 missing for 120 min" in p for p in problems)


def test_five_radar_month_fails_the_full_share_check(tmp_path):
    """2026-09-08 onwards: every slot archived, none with every radar."""
    _make_day(tmp_path, DAY, np.full(288, 5), np.full(288, 0b00011111))
    rep = qh.day_report(DAY, tmp_path)
    problems = qh.evaluate([{"day": "today", "status": "ok", "slots_full": 0,
                             "slots_present": 0, "radars": {}}, rep], 0.9, 60)
    assert any("only 0% of slots have every radar" in p for p in problems)


def test_today_is_not_judged_on_coverage(tmp_path):
    _make_day(tmp_path, DAY, np.r_[np.full(50, 8), np.zeros(238, int)], None)
    rep = qh.day_report(DAY, tmp_path)
    assert qh.evaluate([rep], 0.9, 60) == []


def test_unreadable_store_is_a_problem_even_today(tmp_path):
    path = _make_day(tmp_path, DAY, np.full(288, 8), np.full(288, 0xFF))
    for f in (path / "rate").rglob("*"):
        if f.is_file() and f.name != "zarr.json":
            f.write_bytes(b"truncated")
    rep = qh.day_report(DAY, tmp_path)
    assert rep["status"] == "unreadable"
    assert qh.evaluate([rep], 0.9, 60)


def test_store_from_before_radar_mask_still_reports(tmp_path):
    _make_day(tmp_path, DAY, np.full(288, 8), None)
    rep = qh.day_report(DAY, tmp_path)
    assert rep["status"] == "ok" and rep["slots_full"] == 288 and rep["radars"] == {}


@pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")
def test_mirror_copies_readable_days_and_skips_unreadable(tmp_path):
    good = DAY - dt.timedelta(days=1)
    bad = DAY - dt.timedelta(days=2)
    _make_day(tmp_path / "src", good, np.full(288, 8), np.full(288, 0xFF))
    _make_day(tmp_path / "src", bad, np.full(288, 8), np.full(288, 0xFF))
    reports = {good: qh.day_report(good, tmp_path / "src"),
               bad: {"status": "unreadable", "error": "x"}}
    done = qh.mirror([good, bad], reports, tmp_path / "mirror", tmp_path / "src")
    assert done == [good.isoformat()]
    assert qh.day_report(good, tmp_path / "mirror")["status"] == "ok"
    assert not (tmp_path / "mirror" / f"{bad:%Y/%m}" / f"{bad:%d}.zarr").exists()
