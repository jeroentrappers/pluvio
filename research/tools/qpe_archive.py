"""Continuous QPE archive: composite raw volumes into a permanent store, then let the
raw data go.

The raw captures grow without bound (~35 GB/day for the OPERA single-site feed alone,
plus DWD sweeps and KNMI volumes) while the thing every downstream use actually needs —
serving history, verification, and retraining the nowcast on gauge-validated truth — is
the champion composite. One archived day at 1 km is ~150 MB compressed against ~35 GB
raw: a ~99% reduction, and more importantly a bounded steady state.

⚠️ Compositing is LOSSY. A better clutter classifier or VPR cannot be re-run on deleted
raw. Retention policy, deliberately conservative:

  * composites: kept forever (they are the product);
  * raw: kept RETAIN_DAYS (default 10) as a re-processing window;
  * deletion only for days whose FINAL coverage passes MIN_COVERAGE — a slot is
    final once complete, or once the daily --finalize pass retried it with every
    input still local — and never while a radar with raw on disk is missing from
    most of the day's composite (a reader failure, not an outage);
  * cache stores (re-downloadable upstream) are pruned on age alone, with an
    optional PLUVIO_QPE_CACHE_KEEP_SINCE floor for a window still queued for
    back-processing;
  * --prune is explicit; without it this never deletes anything, and --prune-only
    skips archiving so a slow backfill can never starve the pruner.

Store layout: one zarr group per day, /mnt/storagebox/qpe/YYYY/MM/DD.zarr with
    rate     float16 (288, H, W)   mm/h, NaN = not covered by any radar
    quality  uint8   (288, H, W)   composite Q_r scaled 0-250
    n_radars uint8   (288,)        contributing radars per slot
    present  uint8   (288,)        1 = slot archived (idempotency)
    radar_mask uint8 (288,)        bit i = attrs["radars"][i] contributed (0 = unknown,
                                   on slots archived before the mask existed)
    final    uint8   (288,)        1 = complete, or retried once while all inputs were
                                   still local and not improvable (gates the raw prune)
plus attrs ``radars`` (the bit order) and ``provenance`` (sha256 of this file,
rtcor_chain.py and the calibration file, one entry per combination that wrote to
the day, so training can tell composites made by different code apart).
on the research analysis grid (PLUVIO_GRID_N=768, ~1 km). Each timer tick archives the
newest missing stamps (bounded per run); a daily pass backfills stragglers before the
pruner may touch that day's raw.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import pathlib
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LOG = logging.getLogger("pluvio.qpe_archive")

ARCHIVE_ROOT = pathlib.Path(os.environ.get("PLUVIO_QPE_ROOT", "/mnt/storagebox/qpe"))
RADARS = tuple(os.environ.get(
    "PLUVIO_QPE_RADARS",
    "nlhrw,nldhl,behel,bejab,bewid,deess,denhb,deasb").split(","))
RETAIN_DAYS = int(os.environ.get("PLUVIO_QPE_RETAIN_DAYS", "5"))
MIN_COVERAGE = float(os.environ.get("PLUVIO_QPE_MIN_COVERAGE", "0.90"))
SLOTS_PER_DAY = 288                       # 5-min cadence
MIN_RADARS = 3
LAG_MIN = 15                              # freshest stamp worth attempting

# True raw: unrecoverable once the upstream rolling window moves on. Retention =
# RETAIN_DAYS. Measured 2026-08-31: radar_volumes 56 GB/day, dwd_vol ~11 GB/day —
# at 67 GB/day a 10-day window (~670 GB) does not fit the 1 TB box, 5 days does.
RAW_STORES = (                            # (root, layout) — see prune_raw
    (pathlib.Path("/mnt/storagebox/radar_volumes"), "daydir"),
    (pathlib.Path("/mnt/storagebox/dwd_vol"), "stampfile"),
)
# Cache: re-downloadable from upstream at any time (KNMI archives to 2019), so it gets
# a much shorter window. Measured at 107 GB after one evaluation campaign.
CACHE_STORES = ((pathlib.Path("/mnt/storagebox/knmi_vol"), "stampfile"),)
CACHE_RETAIN_DAYS = int(os.environ.get("PLUVIO_QPE_CACHE_RETAIN_DAYS", "2"))
# How far back the cache sweep looks. The archive-coverage gate used to keep every
# un-archived day's cache forever, which is how 220 GB of KNMI volumes accumulated:
# those files are re-downloadable, so age alone decides, and the sweep has to reach
# back past whatever backlog already exists.
CACHE_HORIZON_DAYS = int(os.environ.get("PLUVIO_QPE_CACHE_HORIZON_DAYS", "400"))
# Floor for the cache sweep: days on or after this date are never cache-pruned, no
# matter how old. Set it while a window is still queued for back-processing.
_keep_since = os.environ.get("PLUVIO_QPE_CACHE_KEEP_SINCE", "").strip()
CACHE_KEEP_SINCE = dt.date.fromisoformat(_keep_since) if _keep_since else None


def _env():
    os.environ["PLUVIO_GRID_N"] = "768"
    os.environ.setdefault("PLUVIO_SWEEP_MERGE", "local")
    os.environ.setdefault("PLUVIO_LOCAL_DH", "1200")


def _slot(stamp: str) -> int:
    return (int(stamp[9:11]) * 60 + int(stamp[11:13])) // 5


def _one(args):
    """Worker: one stamp -> (stamp, rate f16 | None, quality u8 | None, used, missing).

    ``used`` lists the radars that contributed; ``missing`` maps every other radar
    to why ("no data" when nothing was on disk or upstream, else the exception).
    """
    stamp, radars = args
    import warnings
    warnings.filterwarnings("ignore")
    _env()
    from model.geo import GRID, bbox
    from tools.radar_single_site import polar_to_grid
    from tools import rtcor_chain as rc

    bounds = bbox()
    per, used, missing = [], [], {}
    for r in radars:
        try:
            sw = rc.read_sweeps_any(r, stamp)
            if sw:
                per.append(rc.single_radar_h(sw, GRID, bounds, polar_to_grid))
                used.append(r)
            else:
                missing[r] = "no data"
        except Exception as exc:
            missing[r] = f"{type(exc).__name__}: {exc}"[:120]
    if len(per) < MIN_RADARS:
        return stamp, None, None, used, missing
    rate, q = rc.composite_by_height(per, GRID)
    q8 = np.clip(np.nan_to_num(q, nan=0.0) * 250.0, 0, 250).astype("uint8")
    return stamp, rate.astype("float16"), q8, used, missing


def _mask(used, order) -> int:
    """Bitmask of contributing radars, bit i = order[i]."""
    m = 0
    for r in used:
        if r in order:
            m |= 1 << order.index(r)
    return m


def _file_sha256(path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _provenance() -> dict:
    """What produced a slot: compositing is lossy, so training data has to say which
    code and which calibration made it."""
    here = pathlib.Path(__file__).resolve()
    return {
        "qpe_archive_sha256": _file_sha256(here),
        "rtcor_chain_sha256": _file_sha256(here.parent / "rtcor_chain.py"),
        "calibration_sha256": _file_sha256(os.environ.get("PLUVIO_RADAR_CAL", "")) if
        os.environ.get("PLUVIO_RADAR_CAL") else None,
    }


def _record_provenance(root) -> None:
    prov = _provenance()
    seen = list(root.attrs.get("provenance", []))
    if not any({k: v for k, v in p.items() if k != "first_used"} == prov for p in seen):
        seen.append({**prov, "first_used": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})
        root.attrs["provenance"] = seen


def _write_georef(root, shape) -> None:
    """Record the day-store's own georeference as attrs (once). The composite
    is binned onto a regular lat/lon box (edge-referenced, row 0 = north) whose
    extent is whatever ``model.geo.bbox()`` returns in THIS checkout — consumers
    (scoreboard, backend verify) must read these attrs instead of re-deriving
    the box from their own geo module, which may differ."""
    if "bounds" in root.attrs:
        return
    from model.geo import bbox
    w, s, e, n = (float(x) for x in bbox())
    root.attrs.update({
        "bounds": [w, s, e, n],
        "grid_shape": [int(shape[0]), int(shape[1])],
        "grid_crs": "EPSG:4326",
        "grid_row_order": "north_to_south",
        "bounds_convention": "outer_edges",
        "bounds_source": "model.geo.bbox() of the archiving checkout",
    })


def _open_day(day: dt.date, shape):
    import zarr

    path = ARCHIVE_ROOT / f"{day:%Y/%m}" / f"{day:%d}.zarr"
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="a")
    _write_georef(root, shape)
    if "radars" not in root.attrs:
        root.attrs["radars"] = list(RADARS)
    elif list(root.attrs["radars"]) != list(RADARS):
        LOG.warning("%s: store radar order %s differs from configured %s; radar_mask "
                    "bits follow the store's order", path, list(root.attrs["radars"]),
                    list(RADARS))
    _record_provenance(root)
    have = set(getattr(root, "array_keys", lambda: [])())
    def create(name, shp, dtype, chunks, fill):
        if name in have:
            return root[name]
        try:                                # zarr 3
            return root.create_array(name, shape=shp, dtype=dtype,
                                     chunks=chunks, fill_value=fill)
        except (AttributeError, TypeError):  # zarr 2
            return root.create_dataset(name, shape=shp, dtype=dtype,
                                       chunks=chunks, fill_value=fill)
    h, w = shape
    if "final" not in have and "present" in have:
        # A store archived before `final` existed: its complete slots are final.
        order = list(root.attrs["radars"])
        done = (np.asarray(root["present"][:]).astype(bool)
                & (np.asarray(root["n_radars"][:]) >= len(order)))
        create("final", (SLOTS_PER_DAY,), "uint8", (SLOTS_PER_DAY,), 0)[:] = done.astype("uint8")
        have.add("final")
    return path, {
        "rate": create("rate", (SLOTS_PER_DAY, h, w), "float16", (12, h, w), np.nan),
        "quality": create("quality", (SLOTS_PER_DAY, h, w), "uint8", (12, h, w), 0),
        "n_radars": create("n_radars", (SLOTS_PER_DAY,), "uint8", (SLOTS_PER_DAY,), 0),
        "present": create("present", (SLOTS_PER_DAY,), "uint8", (SLOTS_PER_DAY,), 0),
        # bit i set = attrs["radars"][i] contributed (0 on slots archived before this
        # existed: unknown, not "none")
        "radar_mask": create("radar_mask", (SLOTS_PER_DAY,), "uint8", (SLOTS_PER_DAY,), 0),
        # 1 = complete, or retried while every raw/cached input was still local and
        # could not be improved; the raw prune only counts final slots
        "final": create("final", (SLOTS_PER_DAY,), "uint8", (SLOTS_PER_DAY,), 0),
    }, list(root.attrs["radars"])


def _read_day(day: dt.date):
    import zarr

    path = ARCHIVE_ROOT / f"{day:%Y/%m}" / f"{day:%d}.zarr"
    if not path.exists():
        return None
    try:
        return zarr.open_group(str(path), mode="r")
    except Exception:
        return None


def day_coverage(day: dt.date) -> float:
    """Fraction of the day's slots that are final: complete, or retried while their
    inputs were still local and not improvable. This gates the raw prune. Counting
    every archived slot instead (the old rule) let a day composited from 5 of 8
    radars read as fully covered, so its raw went after 5 days and the degraded
    composite became the only record."""
    root = _read_day(day)
    if root is None:
        return 0.0
    try:
        present = np.asarray(root["present"][:]).astype(bool)
        if "final" in set(root.array_keys()):
            final = np.asarray(root["final"][:]).astype(bool)
        else:   # archived before `final` existed: complete slots count as final
            order = list(root.attrs.get("radars", RADARS))
            final = np.asarray(root["n_radars"][:]) >= len(order)
        return float((present & final).mean())
    except Exception:
        return 0.0


def _write_slot(arrs, order, i, rate, q8, used, missing, *, final_if_degraded=False) -> bool:
    """Store one composite result; returns whether the slot holds a composite."""
    nrad = len(used)
    if rate is None:
        # too few radars: n_radars records why. A slot with no radar at all is dead
        # (present, nothing to retry); otherwise it stays absent and is retried.
        arrs["n_radars"][i] = nrad
        arrs["radar_mask"][i] = _mask(used, order)
        arrs["present"][i] = 1 if nrad == 0 else 0
        arrs["final"][i] = 1 if final_if_degraded else 0
        return False
    arrs["rate"][i] = rate
    arrs["quality"][i] = q8
    arrs["n_radars"][i] = nrad
    arrs["radar_mask"][i] = _mask(used, order)
    arrs["present"][i] = 1
    arrs["final"][i] = 1 if (nrad >= len(order) or final_if_degraded) else 0
    return True


def archive(day: dt.date, max_stamps: int, workers: int) -> int:
    """Composite up to max_stamps missing slots of `day` into the archive."""
    _env()
    from model.geo import GRID

    path, arrs, order = _open_day(day, GRID)
    present = np.asarray(arrs["present"][:])
    now = dt.datetime.now(dt.UTC)
    n_rad_arr = np.asarray(arrs["n_radars"][:])
    stamps = []
    for s in range(SLOTS_PER_DAY - 1, -1, -1):          # newest first
        if present[s]:
            # late-data upgrade: a slot archived with an incomplete radar set gets
            # one more chance while its raw is certainly still on disk
            t_slot = dt.datetime(day.year, day.month, day.day, s * 5 // 60, s * 5 % 60,
                                 tzinfo=dt.UTC)
            if (n_rad_arr[s] < len(order)
                    and dt.timedelta(0) < now - t_slot < dt.timedelta(hours=6)):
                stamps.append(t_slot.strftime("%Y%m%dT%H%M"))
                if len(stamps) >= max_stamps:
                    break
            continue
        t = dt.datetime(day.year, day.month, day.day, s * 5 // 60, s * 5 % 60,
                        tzinfo=dt.UTC)
        if now - t < dt.timedelta(minutes=LAG_MIN):
            continue
        stamps.append(t.strftime("%Y%m%dT%H%M"))
        if len(stamps) >= max_stamps:
            break
    if not stamps:
        return 0
    done = 0
    with ProcessPoolExecutor(max_workers=min(workers, len(stamps))) as ex:
        for stamp, rate, q8, used, missing in ex.map(_one, [(s, list(order)) for s in stamps]):
            i = _slot(stamp)
            if present[i] and (rate is None or len(used) <= n_rad_arr[i]):
                continue    # a late-data upgrade that did not improve: keep what we have
            done += _write_slot(arrs, order, i, rate, q8, used, missing)
    LOG.info("%s: archived %d/%d attempted (final coverage now %.1f%%)",
             day, done, len(stamps), 100 * day_coverage(day))
    return done


def finalize(day: dt.date, max_stamps: int, workers: int) -> tuple[int, int, int]:
    """Retry every non-final slot of `day` once, then mark it final.

    Run while the day's inputs are all still local: raw volumes for RETAIN_DAYS, but
    the KNMI volume cache only for CACHE_RETAIN_DAYS, and a KNMI volume not in the
    cache is re-downloaded against the shared 1000-requests/hour API key. So this
    belongs in the daily pass for the last CACHE_RETAIN_DAYS days, never in the prune.

    Returns (attempted, improved, still_not_final). Logs which radars were missing
    and why, so a systematic reader failure shows up the day it starts.
    """
    _env()
    from model.geo import GRID

    _, arrs, order = _open_day(day, GRID)
    present = np.asarray(arrs["present"][:]).astype(bool)
    final = np.asarray(arrs["final"][:]).astype(bool)
    n_old = np.asarray(arrs["n_radars"][:])
    now = dt.datetime.now(dt.UTC)
    todo = []
    for s in range(SLOTS_PER_DAY):
        t = dt.datetime(day.year, day.month, day.day, s * 5 // 60, s * 5 % 60, tzinfo=dt.UTC)
        if final[s] or now - t < dt.timedelta(minutes=LAG_MIN):
            continue
        todo.append((s, t.strftime("%Y%m%dT%H%M")))
    todo = todo[:max_stamps]
    improved = 0
    misses: dict[str, dict[str, int]] = {}
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            for stamp, rate, q8, used, missing in ex.map(_one, [(st, list(order)) for _, st in todo]):
                i = _slot(stamp)
                for r, why in missing.items():
                    misses.setdefault(r, {}).setdefault(why, 0)
                    misses[r][why] += 1
                if rate is not None and (not present[i] or len(used) > n_old[i]):
                    _write_slot(arrs, order, i, rate, q8, used, missing, final_if_degraded=True)
                    improved += 1
                else:
                    arrs["final"][i] = 1     # retried with every input local: as good as it gets
    for r, whys in sorted(misses.items()):
        top = sorted(whys.items(), key=lambda kv: -kv[1])[:2]
        LOG.warning("%s: %s missing from %d retried slots (%s)", day, r, sum(whys.values()),
                    "; ".join(f"{n}x {w}" for w, n in top))
    left = int((~np.asarray(arrs["final"][:]).astype(bool)).sum())
    LOG.info("%s: finalize retried %d slots, improved %d, %d still not final",
             day, len(todo), improved, left)
    return len(todo), improved, left


def _radars_with_raw(day: dt.date) -> set[str]:
    """Radars whose raw input for `day` is still on disk (OPERA single-site day dirs
    and the DWD stamp files). KNMI is a re-downloadable cache, so it never counts."""
    out: set[str] = set()
    daydir = RAW_STORES[0][0] / f"{day:%Y/%m/%d}"
    if daydir.exists():
        for cc in daydir.iterdir():
            if cc.is_dir():
                out |= {r.name for r in cc.iterdir() if r.is_dir() and any(r.iterdir())}
    for root, kind in RAW_STORES[1:]:
        if kind != "stampfile" or not root.exists():
            continue
        for sub in root.iterdir():
            if sub.is_dir() and any(f"{day:%Y%m%d}" in f.name for f in sub.iterdir()):
                out.add(sub.name)
    return out


def _systematically_dropped(day: dt.date) -> list[str]:
    """Configured radars whose raw is on disk but which contributed to under half of
    the day's composited slots: our failure, not an upstream outage. Deleting the
    raw would make it permanent (2026-09-08: three radars dropped out of the
    composite for a month while their raw volumes were being captured)."""
    root = _read_day(day)
    if root is None or "radar_mask" not in set(root.array_keys()):
        return []
    order = list(root.attrs.get("radars", RADARS))
    present = np.asarray(root["present"][:]).astype(bool)
    mask = np.asarray(root["radar_mask"][:])
    known = present & (mask > 0)          # slots archived before radar_mask existed read 0
    if known.sum() < SLOTS_PER_DAY // 4:
        return []
    on_disk = _radars_with_raw(day)
    out = []
    for bit, r in enumerate(order):
        used_frac = float(((mask[known] >> bit) & 1).mean())
        if r in on_disk and used_frac < 0.5:
            out.append(r)
    return out


def prune_raw(today: dt.date) -> None:
    """Delete raw volumes for days old enough AND fully archived. Explicit only."""
    for age in range(RETAIN_DAYS, RETAIN_DAYS + 30):
        day = today - dt.timedelta(days=age)
        cov = day_coverage(day)
        daydir = RAW_STORES[0][0] / f"{day:%Y/%m/%d}"
        if not daydir.exists() and not any(
                _stampfiles(root, day) for root, kind in RAW_STORES[1:] if kind == "stampfile"):
            continue
        if cov < MIN_COVERAGE:
            LOG.warning("keeping raw for %s: final archive coverage %.1f%% < %.0f%%",
                        day, 100 * cov, 100 * MIN_COVERAGE)
            continue
        dropped = _systematically_dropped(day)
        if dropped:
            LOG.warning("keeping raw for %s: %s have raw on disk but are missing from most "
                        "of the composite; re-archive the day once the reader is fixed",
                        day, ", ".join(dropped))
            continue
        if daydir.exists():
            LOG.info("pruning %s (%s archived %.1f%%)", daydir, day, 100 * cov)
            shutil.rmtree(daydir, ignore_errors=True)
        for root, kind in RAW_STORES[1:]:
            if kind != "stampfile":
                continue
            for f in _stampfiles(root, day):
                f.unlink(missing_ok=True)


def prune_cache(today: dt.date) -> int:
    """Delete cache-store files older than CACHE_RETAIN_DAYS. Age only.

    Cache stores hold data upstream still serves (KNMI archives back to 2019), so
    losing a day costs a re-download, not a gap. Gating this on archive coverage —
    as the raw prune must — meant a stretch of days the archiver had not caught up
    on kept its cache indefinitely, which is a slow leak with no upper bound.
    Days on or after CACHE_KEEP_SINCE are held back for pending back-processing.
    """
    removed = 0
    for age in range(CACHE_RETAIN_DAYS, CACHE_HORIZON_DAYS):
        day = today - dt.timedelta(days=age)
        if CACHE_KEEP_SINCE is not None and day >= CACHE_KEEP_SINCE:
            continue
        for root, _ in CACHE_STORES:
            n = 0
            for f in _stampfiles(root, day):
                f.unlink(missing_ok=True)
                n += 1
            if n:
                removed += n
                LOG.info("cache-pruned %d files for %s from %s", n, day, root)
    if CACHE_KEEP_SINCE is not None:
        LOG.info("cache sweep held back days >= %s (pending back-processing)",
                 CACHE_KEEP_SINCE)
    return removed


def _stampfiles(root: pathlib.Path, day: dt.date):
    """Files in flat per-radar dirs whose name carries this day's date."""
    tokens = (f"{day:%Y%m%d}", f"-{day:%Y%m%d}")
    out = []
    if not root.exists():
        return out
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        for f in sub.iterdir():
            name = f.name
            if any(tok in name for tok in tokens):
                out.append(f)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day", help="YYYY-MM-DD to (back)fill; default: today+yesterday catchup")
    p.add_argument("--max-stamps", type=int, default=8,
                   help="bound per run so the timer tick stays short")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prune", action="store_true",
                   help="after archiving, delete raw for old fully-archived days")
    p.add_argument("--prune-only", action="store_true",
                   help="prune and do not archive — the pruning run must not be "
                        "starved by a slow backfill sharing its timeout")
    p.add_argument("--finalize", action="store_true",
                   help="after archiving, retry every non-final slot of --day, or of the "
                        "days whose KNMI cache is still local, once, and mark them final")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    today = dt.datetime.now(dt.UTC).date()
    if args.prune_only:
        prune_raw(today)
        prune_cache(today)
        return 0
    if args.day:
        archive(dt.date.fromisoformat(args.day), args.max_stamps, args.workers)
    else:
        left = args.max_stamps
        for day in (today, today - dt.timedelta(days=1)):
            if left <= 0:
                break
            left -= archive(day, left, args.workers)
    if args.finalize:
        days = ([dt.date.fromisoformat(args.day)] if args.day else
                [today - dt.timedelta(days=a) for a in range(1, CACHE_RETAIN_DAYS + 1)])
        for day in days:
            finalize(day, SLOTS_PER_DAY, args.workers)
    if args.prune:
        prune_raw(today)
        prune_cache(today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
