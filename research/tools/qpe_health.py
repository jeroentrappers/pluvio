"""Daily health check and local mirror of the QPE archive — the training truth.

The archive is the one product meant to be kept forever, yet nothing watched it:
from 2026-09-08 three of the eight radars were missing from the composite for a
month and it went unnoticed, and the only copy lives on a CIFS-mounted Storage Box
that has hung and filled up. This job, run daily:

  1. reads back every recent day-store (``present``, ``n_radars``, ``radar_mask``,
     ``final`` and one ``rate``/``quality`` chunk), so a store a CIFS hang left
     unreadable is found while its raw is still on disk to rebuild it from;
  2. measures per day: slots archived, slots with every radar, final slots, and
     per radar the share of known slots it contributed to and its longest gap;
  3. writes one JSON for anything to scrape and exits 1 when a day is unreadable,
     yesterday's full-radar share is below --min-full, or any radar was missing
     for longer than --max-gap-min (so the systemd unit shows failed);
  4. mirrors every completed, readable day to local disk with rsync, a second copy
     of the archive that does not depend on the Storage Box.

Usage: PYTHONPATH=... python -m tools.qpe_health [--days 3] [--mirror DIR] [--out PATH]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import pathlib
import subprocess
import sys

import numpy as np

LOG = logging.getLogger("pluvio.qpe_health")

ARCHIVE_ROOT = pathlib.Path(os.environ.get("PLUVIO_QPE_ROOT", "/mnt/storagebox/qpe"))
SLOTS_PER_DAY = 288


def _longest_run(flags: np.ndarray) -> int:
    """Longest run of True in a 1-D boolean array."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def day_report(day: dt.date, root: pathlib.Path = ARCHIVE_ROOT) -> dict:
    """Read one day-store back and summarise it. Never raises: an unreadable store
    is reported as such."""
    import zarr

    path = root / f"{day:%Y/%m}" / f"{day:%d}.zarr"
    rep: dict = {"day": day.isoformat(), "path": str(path)}
    if not path.exists():
        rep["status"] = "missing"
        return rep
    try:
        g = zarr.open_group(str(path), mode="r")
        names = set(g.array_keys())
        present = np.asarray(g["present"][:]).astype(bool)
        n = np.asarray(g["n_radars"][:]).astype(int)
        order = list(g.attrs.get("radars", []))
        mask = np.asarray(g["radar_mask"][:]).astype(int) if "radar_mask" in names else None
        final = np.asarray(g["final"][:]).astype(bool) if "final" in names else None
        filled = np.nonzero(present & (n > 0))[0]
        if len(filled):                      # a CIFS hang shows up as a chunk that won't read
            i = int(filled[len(filled) // 2])
            np.asarray(g["rate"][i]), np.asarray(g["quality"][i])
    except Exception as exc:                 # noqa: BLE001 — the report is the point
        rep["status"] = "unreadable"
        rep["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return rep

    full_n = len(order) if order else int(n.max(initial=0))
    rep.update({
        "status": "ok",
        "slots_present": int(present.sum()),
        "slots_full": int((present & (n >= full_n) & (full_n > 0)).sum()),
        "slots_final": None if final is None else int((present & final).sum()),
        "radars": {},
    })
    if mask is not None and order:
        known = present & (mask > 0)        # 0 = archived before the mask existed
        for bit, r in enumerate(order):
            used = ((mask >> bit) & 1).astype(bool)
            missing = known & ~used
            rep["radars"][r] = {
                "known_slots": int(known.sum()),
                "contributed_pct": round(100.0 * float(used[known].mean()), 1) if known.any() else None,
                "longest_gap_min": 5 * _longest_run(missing),
            }
    return rep


def evaluate(reports: list[dict], min_full: float, max_gap_min: int) -> list[str]:
    """Problems worth failing the unit for. The newest day is still filling up, so
    coverage and gap thresholds apply to the completed days only."""
    problems = []
    for rep in reports:
        if rep["status"] == "unreadable":
            problems.append(f"{rep['day']}: store unreadable ({rep['error']})")
    for rep in reports[1:]:
        if rep["status"] != "ok":
            if rep["status"] == "missing":
                problems.append(f"{rep['day']}: no archive store")
            continue
        full = rep["slots_full"] / SLOTS_PER_DAY
        if full < min_full:
            problems.append(f"{rep['day']}: only {100 * full:.0f}% of slots have every radar "
                            f"({rep['slots_present']} archived)")
        for r, m in rep["radars"].items():
            if m["longest_gap_min"] > max_gap_min:
                problems.append(f"{rep['day']}: {r} missing for {m['longest_gap_min']} min "
                                f"(contributed to {m['contributed_pct']}% of slots)")
    return problems


def mirror(days: list[dt.date], reports: dict, dest: pathlib.Path,
           root: pathlib.Path = ARCHIVE_ROOT) -> list[str]:
    """rsync each completed, readable day to `dest`. Returns the days mirrored."""
    done = []
    for day in days:
        if reports.get(day, {}).get("status") != "ok":
            continue
        src = root / f"{day:%Y/%m}" / f"{day:%d}.zarr"
        out = dest / f"{day:%Y/%m}"
        out.mkdir(parents=True, exist_ok=True)
        # No --delete: a chunk file lost on the Storage Box reads back as fill
        # values, not as an error, so mirroring deletions would let the one bad copy
        # erase the good one.
        r = subprocess.run(["rsync", "-a", f"{src}/", f"{out / f'{day:%d}.zarr'}/"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            LOG.warning("mirror %s failed: %s", day, r.stderr.strip()[:200])
            continue
        done.append(day.isoformat())
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, default=3, help="days to check, newest = today")
    p.add_argument("--min-full", type=float, default=0.90,
                   help="minimum share of a completed day's slots with every radar")
    p.add_argument("--max-gap-min", type=int, default=60,
                   help="longest a radar may be missing from a completed day")
    p.add_argument("--mirror", type=pathlib.Path, default=None,
                   help="local directory to rsync completed, readable days into")
    p.add_argument("--mirror-days", type=int, default=7,
                   help="how many completed days back to (re-)mirror each run")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/opt/pluvio/serve/qpe_health.json"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    today = dt.datetime.now(dt.UTC).date()
    check = [today - dt.timedelta(days=a) for a in range(args.days)]
    reports = [day_report(d) for d in check]
    problems = evaluate(reports, args.min_full, args.max_gap_min)

    mirrored = []
    if args.mirror:
        back = [today - dt.timedelta(days=a) for a in range(1, args.mirror_days + 1)]
        by_day = {d: r for d, r in zip(check, reports)}
        by_day.update({d: day_report(d) for d in back if d not in by_day})
        for d in back:
            if by_day[d]["status"] == "unreadable":
                problems.append(f"{d}: store unreadable, not mirrored ({by_day[d]['error']})")
        mirrored = mirror(back, by_day, args.mirror)

    out = {"generated": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
           "days": reports, "problems": problems, "mirrored": mirrored}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(args.out)

    for rep in reports:
        if rep["status"] == "ok":
            LOG.info("%s: %d archived, %d with every radar, %s final", rep["day"],
                     rep["slots_present"], rep["slots_full"], rep["slots_final"])
    for msg in problems:
        LOG.warning("%s", msg)
    if mirrored:
        LOG.info("mirrored %s to %s", ", ".join(mirrored), args.mirror)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
