"""The QPE archive as training data: what it records about each slot, and when it
lets the raw go.

The motivating loss: from 2026-09-08 three of the eight radars dropped out of the
composite for a month. Every slot still counted as archived, so each day's raw was
deleted after five days and the 5-radar composite became the only record, with
nothing in it saying which radars were missing.
"""

from __future__ import annotations

import datetime as dt
import importlib
import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

RADARS = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"]
GRID = (4, 4)
DAY = dt.date(2026, 9, 8)


class _InlineExecutor:
    """ProcessPoolExecutor stand-in: the fake _one must run in this process."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return [fn(x) for x in items]


@pytest.fixture()
def qa(tmp_path, monkeypatch):
    geo = types.ModuleType("model.geo")
    geo.GRID = GRID
    geo.bbox = lambda: (0.0, 50.0, 4.0, 54.0)
    monkeypatch.setitem(sys.modules, "model.geo", geo)
    monkeypatch.setenv("PLUVIO_QPE_ROOT", str(tmp_path / "qpe"))
    monkeypatch.setenv("PLUVIO_QPE_RADARS", ",".join(RADARS))
    mod = importlib.reload(importlib.import_module("tools.qpe_archive"))
    mod.RAW_STORES = ((tmp_path / "radar_volumes", "daydir"),
                      (tmp_path / "dwd_vol", "stampfile"))
    mod.CACHE_STORES = ((tmp_path / "knmi_vol", "stampfile"),)
    mod.RETAIN_DAYS = 5
    monkeypatch.setattr(mod, "ProcessPoolExecutor", _InlineExecutor)
    return mod


def _fake_one(available):
    """_one that composites whichever radars `available(stamp)` returns."""
    def one(args):
        stamp, radars = args
        used = [r for r in radars if r in available(stamp)]
        missing = {r: "no data" for r in radars if r not in used}
        if len(used) < 3:
            return stamp, None, None, used, missing
        return (stamp, np.full(GRID, float(len(used)), "float16"),
                np.full(GRID, 100, "uint8"), used, missing)
    return one


def _store(qa):
    import zarr
    return zarr.open_group(str(qa.ARCHIVE_ROOT / f"{DAY:%Y/%m}" / f"{DAY:%d}.zarr"), mode="r")


def _freeze_now(qa, monkeypatch, when):
    real = dt.datetime

    class FixedDT(real):
        @classmethod
        def now(cls, tz=None):
            return when

    monkeypatch.setattr(qa.dt, "datetime", FixedDT)


def test_slot_records_radar_mask_radar_order_and_provenance(qa, monkeypatch):
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: {"r0", "r2", "r5", "r7"}))
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 8, 0, 30, tzinfo=dt.UTC))
    qa.archive(DAY, max_stamps=1, workers=1)
    g = _store(qa)
    i = int(np.nonzero(np.asarray(g["present"][:]))[0][0])
    assert int(g["radar_mask"][i]) == 0b10100101
    assert int(g["n_radars"][i]) == 4
    assert int(g["final"][i]) == 0                  # degraded: not final yet
    assert list(g.attrs["radars"]) == RADARS
    assert g.attrs["provenance"][0]["qpe_archive_sha256"]


def test_complete_slot_is_final_immediately(qa, monkeypatch):
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS)))
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 8, 0, 30, tzinfo=dt.UTC))
    qa.archive(DAY, max_stamps=1, workers=1)
    g = _store(qa)
    i = int(np.nonzero(np.asarray(g["present"][:]))[0][0])
    assert int(g["final"][i]) == 1


def test_late_upgrade_that_does_not_improve_keeps_the_composite(qa, monkeypatch):
    """The 6-h late-data retry used to overwrite n_radars and clear `present` on a
    slot that already held a good composite whenever the retry got fewer radars."""
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 8, 0, 30, tzinfo=dt.UTC))
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:6])))
    qa.archive(DAY, max_stamps=1, workers=1)
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:2])))   # worse now
    qa.archive(DAY, max_stamps=1, workers=1)
    g = _store(qa)
    i = int(np.nonzero(np.asarray(g["present"][:]))[0][0])
    assert int(g["present"][i]) == 1
    assert int(g["n_radars"][i]) == 6


def test_finalize_retries_degraded_slots_once_and_keeps_improvements(qa, monkeypatch):
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 9, 3, 40, tzinfo=dt.UTC))
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:5])))
    qa.archive(DAY, max_stamps=4, workers=1)
    # the late radars' files arrived: even slots now have all 8
    late = lambda s: set(RADARS) if int(s[11:13]) % 10 == 0 else set(RADARS[:5])
    monkeypatch.setattr(qa, "_one", _fake_one(late))
    attempted, improved, left = qa.finalize(DAY, 288, 1)
    assert attempted == 288 and left == 0
    assert improved > 0
    g = _store(qa)
    n = np.asarray(g["n_radars"][:])
    assert set(np.unique(n[np.asarray(g["present"][:]).astype(bool)])) == {5, 8}
    assert np.asarray(g["final"][:]).all()
    assert qa.day_coverage(DAY) == pytest.approx(1.0)


def test_day_coverage_counts_only_final_slots(qa, monkeypatch):
    """The old gate counted any archived slot: 288 slots of 5 radars read as 100%."""
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 9, 3, 40, tzinfo=dt.UTC))
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:5])))
    qa.archive(DAY, max_stamps=288, workers=1)
    assert np.asarray(_store(qa)["present"][:]).all()
    assert qa.day_coverage(DAY) == 0.0


def test_store_from_before_final_existed_counts_complete_slots(qa):
    import zarr
    path = qa.ARCHIVE_ROOT / f"{DAY:%Y/%m}" / f"{DAY:%d}.zarr"
    path.parent.mkdir(parents=True)
    g = zarr.open_group(str(path), mode="a")
    g.attrs["radars"] = RADARS
    for name, val in (("present", 1), ("n_radars", 8)):
        g.create_array(name, shape=(288,), dtype="uint8", fill_value=0)[:] = val
    g["n_radars"][:144] = 5
    assert qa.day_coverage(DAY) == pytest.approx(0.5)
    # opening it for writing materialises `final` with the same answer
    qa._open_day(DAY, GRID)
    assert qa.day_coverage(DAY) == pytest.approx(0.5)


def _raw(qa, radar, cc="BE"):
    d = qa.RAW_STORES[0][0] / f"{DAY:%Y/%m/%d}" / cc / radar
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{radar}@{DAY:%Y%m%d}T0000@DBZH.h5").write_bytes(b"x")
    return d


def test_prune_keeps_raw_of_a_radar_the_composite_dropped(qa, monkeypatch):
    """r5-r7 have raw on disk but never made it into the composite: our failure.
    Their raw must survive the prune even though every slot is final."""
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 9, 3, 40, tzinfo=dt.UTC))
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:5])))
    qa.archive(DAY, max_stamps=288, workers=1)
    qa.finalize(DAY, 288, 1)
    assert qa.day_coverage(DAY) == pytest.approx(1.0)
    for r in RADARS:
        _raw(qa, r)
    assert qa._systematically_dropped(DAY) == ["r5", "r6", "r7"]
    qa.prune_raw(DAY + dt.timedelta(days=6))
    assert (qa.RAW_STORES[0][0] / f"{DAY:%Y/%m/%d}").exists()


def test_prune_deletes_raw_when_the_missing_radar_has_no_raw(qa, monkeypatch):
    """An upstream outage (no raw for r7 at all) must not hold the day's raw forever."""
    _freeze_now(qa, monkeypatch, dt.datetime(2026, 9, 9, 3, 40, tzinfo=dt.UTC))
    monkeypatch.setattr(qa, "_one", _fake_one(lambda s: set(RADARS[:7])))
    qa.archive(DAY, max_stamps=288, workers=1)
    qa.finalize(DAY, 288, 1)
    for r in RADARS[:7]:
        _raw(qa, r)
    assert qa._systematically_dropped(DAY) == []
    qa.prune_raw(DAY + dt.timedelta(days=6))
    assert not (qa.RAW_STORES[0][0] / f"{DAY:%Y/%m/%d}").exists()
