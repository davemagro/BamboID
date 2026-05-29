#!/usr/bin/env python3
"""
BamboID Session Log Reviewer
==============================
Pretty-prints recent identification sessions from the JSONL log.

Usage
-----
    python scripts/review_sessions.py              # last 20 sessions
    python scripts/review_sessions.py --last 50    # last 50 sessions
    python scripts/review_sessions.py --date 2025-05-27   # one day
    python scripts/review_sessions.py --unknown    # unidentified only
    python scripts/review_sessions.py --species "Bambusa vulgaris"

Log location: ~/.local/share/bamboid/session_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path.home() / ".local" / "share" / "bamboid" / "session_log.jsonl"
_UNIDENTIFIED_ID = -1


def _parse_args():
    ap = argparse.ArgumentParser(
        description="Review BamboID identification sessions."
    )
    ap.add_argument("--last",    type=int, default=20,
                    metavar="N", help="Show last N sessions (default: 20)")
    ap.add_argument("--date",    default=None,
                    metavar="YYYY-MM-DD", help="Filter to a specific date (UTC)")
    ap.add_argument("--unknown", action="store_true",
                    help="Show only sessions where the specimen was not identified")
    ap.add_argument("--species", default=None,
                    metavar="NAME", help="Show only sessions matching this species name")
    ap.add_argument("--log",     default=str(LOG_PATH),
                    metavar="PATH", help="Path to the JSONL log file")
    return ap.parse_args()


def _load(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    sessions = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                sessions.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # skip malformed lines
    return sessions


def _fmt_time(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone().strftime("%Y-%m-%d  %H:%M:%S")
    except Exception:
        return iso


def _print_session(s: dict, idx: int, total: int):
    top     = s.get("top_result", {})
    sid     = top.get("species_id")
    name    = top.get("scientific_name", "?")
    com     = top.get("common_name", "")
    pct     = top.get("confidence_pct", 0)
    images  = s.get("images", [])
    n_img   = s.get("n_images", len(images))
    cap_idx = s.get("capture_index")          # None for old logs without this field
    ts      = _fmt_time(s.get("timestamp", ""))
    mode    = s.get("mode", "bamboid")

    W = 62
    print(f"┌{'─' * W}┐")
    num_tag = f"  #{idx}/{total}"
    ts_tag  = ts
    spacer  = W - 2 - len(num_tag) - len(ts_tag)
    print(f"│{num_tag}{' ' * max(spacer, 1)}{ts_tag}  │")
    print(f"├{'─' * W}┤")

    # Result line
    if sid is None:
        result_line = "  No species registered"
        conf_tag    = ""
    elif sid == _UNIDENTIFIED_ID:
        result_line = "  ✗  Cannot identify"
        conf_tag    = ""
    else:
        result_line = f"  ✓  {name}"
        conf_tag    = f"  {pct:.0f}%"
        if com:
            result_line += f"  ({com})"

    r_pad = W - 2 - len(result_line.rstrip()) - len(conf_tag)
    print(f"│{result_line}{' ' * max(r_pad, 1)}{conf_tag}  │")

    # Image count + capture index + mode
    cap_str  = f"  capture {cap_idx}" if cap_idx is not None else ""
    img_tag  = f"  {n_img} image{'s' if n_img != 1 else ''} captured{cap_str}"
    mode_tag = f"[{mode}]  "
    m_pad    = W - 2 - len(img_tag) - len(mode_tag)
    print(f"│{img_tag}{' ' * max(m_pad, 1)}{mode_tag}│")

    # Image paths (truncated if long)
    for i, path in enumerate(images, 1):
        p   = path if len(path) <= W - 6 else "…" + path[-(W - 7):]
        row = f"    {i}. {p}"
        print(f"│{row:<{W}}│")

    # Runner-up results
    all_r = s.get("all_results", [])
    if len(all_r) > 1:
        others = [f"#{r[0]} {r[1]*100:.0f}%" for r in all_r[1:4]]
        row = "  also: " + "  ·  ".join(others)
        print(f"│{row:<{W}}│")

    print(f"└{'─' * W}┘")


def main():
    args    = _parse_args()
    log_p   = Path(args.log)
    sessions = _load(log_p)

    if not sessions:
        print(f"No sessions found in {log_p}")
        sys.exit(0)

    # ── Filters ──────────────────────────────────────────────────────────
    if args.date:
        sessions = [s for s in sessions
                    if s.get("timestamp", "").startswith(args.date)]

    if args.unknown:
        sessions = [s for s in sessions
                    if s.get("top_result", {}).get("species_id") == _UNIDENTIFIED_ID]

    if args.species:
        needle = args.species.lower()
        sessions = [s for s in sessions
                    if needle in s.get("top_result", {})
                                  .get("scientific_name", "").lower()
                    or needle in s.get("top_result", {})
                                  .get("common_name", "").lower()]

    sessions = sessions[-args.last:]

    if not sessions:
        print("No sessions match the given filters.")
        sys.exit(0)

    total = len(sessions)
    print(f"\n  BamboID Session Log — {total} session(s)  [{log_p}]\n")
    for i, s in enumerate(sessions, 1):
        _print_session(s, i, total)
        print()


if __name__ == "__main__":
    main()
