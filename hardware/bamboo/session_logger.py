"""
BamboID Session Logger
=======================
Appends one JSON record per completed identification session to a JSONL file:

    ~/.local/share/bamboid/session_log.jsonl

Every line is a self-contained JSON object — easy to tail, grep, or parse.
Images are referenced by their on-disk paths; nothing is copied.

Schema
------
{
  "timestamp":     "2025-05-27T10:30:00+00:00",  // ISO-8601 UTC
  "session_id":    "20250527_103000",             // sortable; shared by all captures in a session
  "capture_index": 2,                             // 1-based; increases with each Add Photo
  "n_images":      3,
  "images":        ["/home/rpi/Pictures/bamboid/identify_20250527_103000_123.jpg", ...],
  "top_result":    {
      "species_id":      3,
      "scientific_name": "Bambusa vulgaris",
      "common_name":     "Kawayan tinik",
      "confidence_pct":  87.4
  },
  "all_results": [[3, 0.874], [7, 0.063], ...],  // (species_id, raw_confidence)
  "mode":        "bamboid"                        // "bamboid" | "collect"
}

For an unidentified result, top_result.species_id == -1.
For an empty-DB result, top_result.species_id == null.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# Keep in sync with bamboo.model.UNIDENTIFIED_ID
_UNIDENTIFIED_ID = -1

LOG_PATH = Path.home() / ".local" / "share" / "bamboid" / "session_log.jsonl"


def log_session(
    image_paths: list,
    results: list,              # [(species_id, confidence), …] sorted desc
    db,                         # BambooDatabase — read-only name lookups
    session_id: str = "",       # shared ID for all captures in one session
    capture_index: int = 1,     # 1-based index of this capture within the session
    mode: str = "bamboid",
) -> None:
    """Append one record to ``session_log.jsonl``.

    Called after every capture so the log shows how confidence evolves as
    more images are added.  All captures in the same session share the same
    ``session_id`` so they can be grouped for analysis.

    Safe to call from the Qt main thread — appending one line is negligible I/O.
    Errors are logged as warnings and never raised to the caller.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    if not session_id:
        session_id = now.strftime("%Y%m%d_%H%M%S")

    # ── Build top-result block ────────────────────────────────────────────
    if not results:
        top = {
            "species_id":      None,
            "scientific_name": "No species registered",
            "common_name":     "",
            "confidence_pct":  0.0,
        }
    else:
        sid, conf = results[0]
        if sid == _UNIDENTIFIED_ID:
            top = {
                "species_id":      _UNIDENTIFIED_ID,
                "scientific_name": "Cannot identify",
                "common_name":     "",
                "confidence_pct":  0.0,
            }
        else:
            sp  = db.get_species_by_id(sid) or {}
            top = {
                "species_id":      sid,
                "scientific_name": sp.get("scientific_name", f"Species #{sid}"),
                "common_name":     sp.get("common_name", ""),
                "confidence_pct":  round(conf * 100, 1),
            }

    entry = {
        "timestamp":     now.isoformat(),
        "session_id":    session_id,
        "capture_index": capture_index,
        "n_images":      len(image_paths),
        "images":        [str(p) for p in image_paths],
        "top_result":    top,
        "all_results":   [[sid, round(conf, 4)] for sid, conf in results],
        "mode":          mode,
    }

    try:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info(
            "Session logged — %s [capture %d]  |  %s  %.0f%%  |  %d image(s)",
            session_id,
            capture_index,
            top["scientific_name"],
            top["confidence_pct"],
            len(image_paths),
        )
    except OSError as exc:
        logger.warning("Could not write session log: %s", exc)
