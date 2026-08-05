"""
Re-run BamboID inference on a folder of session images and produce an HTML report.

For each session subfolder the script simulates the multi-image accumulation flow
exactly as HomeScreen does: encode each image with the frozen DINOv3 backbone,
then for i = 1..N call identify_from_embeddings(embs[:i], prototypes) and record
the prediction.  The LP head is trained once (cached by prototype hash) and reused
across all sessions.

Usage:
    python scripts/run_session_inference.py
    python scripts/run_session_inference.py --images results/session_images_20260528
                                             --db     results/species.db
                                             --out    results/session_inference_report.html
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# ── Make hardware/bamboo importable ──────────────────────────────────────────
_ROOT = Path(__file__).resolve().parents[3]   # research_ai/
_HW   = _ROOT / "hardware"
if str(_HW) not in sys.path:
    sys.path.insert(0, str(_HW))

from bamboo.model    import DinoLinearProbeModel  # noqa: E402
from bamboo.database import BambooDatabase        # noqa: E402


# ── Helpers ──────────────────────────────────────────────────────────────────

def _conf_class(pct: float) -> str:
    if pct >= 80:   return "high"
    if pct >= 50:   return "mid"
    if pct > 0:     return "low"
    return "ood"


def _parse_folder_name(folder: Path) -> tuple[str, str]:
    """'20260528_142349__Bambusa_vulgaris_Wamin' → (session_id, logged_species)."""
    parts = folder.name.split("__", 1)
    sid     = parts[0]
    species = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    return sid, species


# ── Session log loader ───────────────────────────────────────────────────────

def load_session_log(log_path: Path) -> dict:
    """Return {session_id: {capture_index: {name, common, conf_pct, ood}}}."""
    lookup: dict = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = e.get("session_id", "")
        cap = e.get("capture_index", 0)
        top = e.get("top_result", {})
        ood = top.get("species_id") == -1
        lookup.setdefault(sid, {})[cap] = {
            "name":     top.get("scientific_name", ""),
            "common":   top.get("common_name", ""),
            "conf_pct": top.get("confidence_pct", 0.0),
            "ood":      ood,
        }
    return lookup


# ── Inference runner ─────────────────────────────────────────────────────────

def run_sessions(images_dir: Path, db_path: Path, log_lookup: dict | None = None) -> list[dict]:
    print("Loading DinoLinearProbeModel …")
    model = DinoLinearProbeModel(device="cpu", ood_gate=True)

    print(f"Loading prototypes from {db_path} …")
    db         = BambooDatabase(db_path=db_path)
    prototypes = db.get_all_prototypes()
    n_species  = len(prototypes)
    print(f"  {n_species} species registered")

    species_names: dict[int, dict] = {
        sid: db.get_species_by_id(sid) or {}
        for sid in prototypes
    }

    session_dirs = sorted(d for d in images_dir.iterdir() if d.is_dir())
    print(f"\nProcessing {len(session_dirs)} sessions …\n")

    all_sessions = []

    for sdir in session_dirs:
        sid, logged_species = _parse_folder_name(sdir)
        images = sorted(sdir.glob("*.jpg"))   # filename = timestamp → chronological

        if not images:
            continue

        print(f"  {sid}  [{len(images)} imgs]  logged={logged_species}")

        # ── Encode all images (backbone runs once per image) ──────────────
        embs = []
        for img in images:
            embs.append(model.encode(str(img)))

        # ── Accumulation: predict at each step ───────────────────────────
        steps = []
        for i in range(1, len(embs) + 1):
            results = model.identify_from_embeddings(embs[:i], prototypes)

            if not results:
                step = {
                    "n_images":    i,
                    "image_path":  str(images[i - 1].relative_to(images_dir.parent)),
                    "top_id":      None,
                    "top_name":    "No species registered",
                    "conf_pct":    0.0,
                    "ood":         False,
                    "all_results": [],
                }
            else:
                top_id, top_conf = results[0]
                ood = (top_id == -1)
                if ood and len(results) > 1:
                    top_id, top_conf = results[1]   # show best-guess even when rejected

                sp_info  = species_names.get(top_id, {})
                top_name = sp_info.get("scientific_name", f"Species #{top_id}") if not ood else "Cannot identify"

                common_name = sp_info.get("common_name", "") if not ood else ""

                step = {
                    "n_images":    i,
                    "image_path":  str(images[i - 1].relative_to(images_dir.parent)),
                    "top_id":      top_id,
                    "top_name":    top_name,
                    "top_common":  common_name,
                    "conf_pct":    round(top_conf * 100, 1),
                    "ood":         ood,
                    "all_results": [
                        {
                            "id":     r[0],
                            "name":   species_names.get(r[0], {}).get("scientific_name", f"Species #{r[0]}"),
                            "common": species_names.get(r[0], {}).get("common_name", ""),
                            "pct":    round(r[1] * 100, 1),
                        }
                        for r in results if r[0] != -1
                    ],
                }

            # Attach live-app prediction for this capture index if available
            if log_lookup and sid in log_lookup:
                logged = log_lookup[sid].get(i, {})
            else:
                logged = {}
            step["logged_name"]    = logged.get("name", "")
            step["logged_common"]  = logged.get("common", "")
            step["logged_conf"]    = logged.get("conf_pct", None)
            step["logged_ood"]     = logged.get("ood", False)

            steps.append(step)

        final = steps[-1]
        match = (
            final["top_name"].lower() in logged_species.lower()
            or logged_species.lower() in final["top_name"].lower()
        ) and not final["ood"]

        all_sessions.append({
            "session_id":     sid,
            "logged_species": logged_species,
            "n_images":       len(images),
            "steps":          steps,
            "final_name":     final["top_name"],
            "final_common":   final.get("top_common", ""),
            "final_conf":     final["conf_pct"],
            "final_ood":      final["ood"],
            "match":          match,
        })

    db.close()
    return all_sessions, n_species


# ── HTML generation ──────────────────────────────────────────────────────────

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BamboID Session Inference Report — {date}</title>
<style>
  :root {{
    --bg: #0f0f0f; --card: #161616; --border: #252525;
    --text: #e0e0e0; --sub: #888; --accent: #81c784;
    --high: #81c784; --high-bg: #1e3a1e;
    --mid:  #ffcc02; --mid-bg:  #2a2010;
    --low:  #e57373; --low-bg:  #2a1010;
    --ood:  #9e9e9e; --ood-bg:  #1e1e1e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: system-ui, sans-serif; font-size: 14px; }}
  a {{ color: var(--accent); text-decoration: none; }}

  /* ── Header ── */
  header {{ background: #141414; border-bottom: 1px solid var(--border); padding: 20px 28px; }}
  header h1 {{ font-size: 20px; font-weight: 700; color: var(--accent); margin-bottom: 4px; }}
  header p  {{ color: var(--sub); font-size: 12px; }}
  .meta-row {{ display: flex; gap: 24px; margin-top: 12px; flex-wrap: wrap; }}
  .meta-pill {{ background: #1e1e1e; border: 1px solid var(--border); border-radius: 6px;
                padding: 6px 14px; font-size: 12px; }}
  .meta-pill span {{ color: var(--accent); font-weight: 700; }}

  /* ── Summary table ── */
  .summary-section {{ padding: 24px 28px; }}
  .summary-section h2 {{ font-size: 15px; font-weight: 600; margin-bottom: 14px; color: #ccc; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #1a1a1a; padding: 8px 12px; text-align: left; color: var(--sub);
        font-weight: 600; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #1a1a1a; vertical-align: middle; }}
  tr:hover td {{ background: #181818; }}
  .summary-table tr td:first-child {{ font-family: monospace; font-size: 12px; color: var(--sub); }}
  .match-yes {{ color: var(--high); font-weight: 700; }}
  .match-no  {{ color: var(--low); }}

  /* ── Confidence badge ── */
  .badge {{ display: inline-block; border-radius: 10px; padding: 2px 10px;
            font-size: 11px; font-weight: 700; white-space: nowrap; }}
  .badge.high {{ background: var(--high-bg); color: var(--high); }}
  .badge.mid  {{ background: var(--mid-bg);  color: var(--mid);  }}
  .badge.low  {{ background: var(--low-bg);  color: var(--low);  }}
  .badge.ood  {{ background: var(--ood-bg);  color: var(--ood);  }}

  /* ── Confidence bar ── */
  .bar-wrap {{ display: flex; align-items: center; gap: 8px; min-width: 120px; }}
  .bar {{ height: 6px; border-radius: 3px; flex-shrink: 0; }}
  .bar.high {{ background: var(--high); }}
  .bar.mid  {{ background: var(--mid);  }}
  .bar.low  {{ background: var(--low);  }}
  .bar.ood  {{ background: var(--ood);  }}

  /* ── Session cards ── */
  .sessions {{ padding: 0 28px 40px; display: flex; flex-direction: column; gap: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  .card-header {{ display: flex; align-items: center; gap: 14px; padding: 14px 18px;
                  cursor: pointer; user-select: none; }}
  .card-header:hover {{ background: #1a1a1a; }}
  .card-sid   {{ font-family: monospace; font-size: 12px; color: var(--sub); flex-shrink: 0; }}
  .card-logged {{ font-size: 13px; color: #bbb; flex: 1; font-style: italic; }}
  .card-arrow {{ font-size: 12px; color: var(--sub); flex-shrink: 0; transition: transform .2s; }}
  .card.open .card-arrow {{ transform: rotate(90deg); }}
  .card-body  {{ display: none; border-top: 1px solid var(--border); overflow-x: auto; }}
  .card.open .card-body {{ display: block; }}

  /* ── Capture timeline table ── */
  .timeline-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .timeline-table th {{ background: #111; }}
  .timeline-table td {{ border-bottom: 1px solid #111; padding: 6px 12px; vertical-align: middle; }}
  .timeline-table tr:last-child td {{ border-bottom: none; }}
  .thumb {{ width: 72px; height: 72px; object-fit: cover; border-radius: 4px;
            border: 1px solid #2a2a2a; display: block; background: #111; }}
  .species-name {{ font-style: italic; }}
  .ood-row td {{ opacity: 0.6; }}

  /* ── Sparkline chart ── */
  .spark-section {{ padding: 12px 18px 4px; }}
  .spark-section h4 {{ font-size: 11px; color: var(--sub); margin-bottom: 6px; }}
  .spark {{ display: flex; align-items: flex-end; gap: 3px; height: 40px; }}
  .spark-bar {{ width: 14px; border-radius: 2px 2px 0 0; min-height: 2px; flex-shrink: 0; }}
</style>
</head>
<body>

<header>
  <h1>BamboID — Session Inference Report</h1>
  <p>Re-ran DINOv3 ViT-S+/16 + Linear Probe on captured images, simulating per-image accumulation</p>
  <div class="meta-row">
    <div class="meta-pill">Date captured <span>2026-05-28</span></div>
    <div class="meta-pill">Sessions <span>{n_sessions}</span></div>
    <div class="meta-pill">Images <span>{n_images}</span></div>
    <div class="meta-pill">Species registered <span>{n_species}</span></div>
    <div class="meta-pill">Report generated <span>{date}</span></div>
    <div class="meta-pill">Correct final prediction <span>{n_correct}/{n_sessions}</span></div>
  </div>
</header>

<div class="summary-section">
  <h2>Summary — final prediction per session</h2>
  <table class="summary-table">
    <thead>
      <tr>
        <th>Session ID</th>
        <th>Logged species</th>
        <th>Final prediction</th>
        <th>Confidence</th>
        <th>Images</th>
        <th>Match</th>
      </tr>
    </thead>
    <tbody>
{summary_rows}
    </tbody>
  </table>
</div>

<div class="sessions">
  <h2 style="padding: 0 0 8px; font-size:15px; font-weight:600; color:#ccc;">Session detail</h2>
{session_cards}
</div>

<script>
  document.querySelectorAll('.card-header').forEach(h => {{
    h.addEventListener('click', () => h.parentElement.classList.toggle('open'));
  }});
</script>
</body>
</html>
"""


def _summary_row(s: dict) -> str:
    cc   = _conf_class(s["final_conf"])
    ood  = s["final_ood"]
    badge_text = "OOD rejected" if ood else f"{s['final_conf']}%"
    match_html = '<span class="match-yes">&#10003;</span>' if s["match"] else '<span class="match-no">&#10007;</span>'

    if ood:
        name_display = "<span style='color:var(--ood)'>Cannot identify</span>"
    else:
        common = s.get("final_common", "")
        common_html = f"<br><span style='color:var(--sub);font-size:11px'>{common}</span>" if common else ""
        name_display = f"<i>{s['final_name']}</i>{common_html}"

    return (
        f"      <tr>"
        f"<td>{s['session_id']}</td>"
        f"<td><i>{s['logged_species']}</i></td>"
        f"<td class='species-name'>{name_display}</td>"
        f"<td><span class='badge {cc}'>{badge_text}</span></td>"
        f"<td>{s['n_images']}</td>"
        f"<td>{match_html}</td>"
        f"</tr>"
    )


def _spark(steps: list[dict]) -> str:
    max_conf = max((st["conf_pct"] for st in steps), default=1) or 1
    bars = []
    for st in steps:
        pct = st["conf_pct"]
        h   = max(2, int(pct / max_conf * 40))
        cc  = _conf_class(pct)
        bars.append(f'<div class="spark-bar {cc}" style="height:{h}px" title="{pct}%"></div>')
    return (
        '<div class="spark-section">'
        '<h4>Confidence over captures</h4>'
        f'<div class="spark">{"".join(bars)}</div>'
        '</div>'
    )


def _step_rows(steps: list[dict], images_base: Path, report_path: Path) -> str:
    rows = []
    for st in steps:
        cc      = _conf_class(st["conf_pct"])
        ood_cls = " ood-row" if st["ood"] else ""
        badge   = "OOD rejected" if st["ood"] else f"{st['conf_pct']}%"

        # Relative path from report file to image
        img_abs = report_path.parent / st["image_path"]
        try:
            img_rel = img_abs.relative_to(report_path.parent)
        except ValueError:
            img_rel = img_abs

        bar_w = int(st["conf_pct"] * 1.4)  # scale to ~140px max

        common = st.get("top_common", "")
        common_html = (
            f"<br><span style='color:var(--sub);font-size:11px;font-style:normal'>{common}</span>"
            if common else ""
        )

        # Live-app (logged) prediction column
        l_name   = st.get("logged_name", "")
        l_common = st.get("logged_common", "")
        l_conf   = st.get("logged_conf")
        l_ood    = st.get("logged_ood", False)
        if not l_name:
            logged_cell = "<span style='color:#444'>—</span>"
        elif l_ood:
            logged_cell = "<span style='color:var(--ood);font-style:italic'>Cannot identify</span>"
        else:
            l_cc = _conf_class(l_conf or 0)
            l_common_html = (
                f"<br><span style='color:var(--sub);font-size:11px;font-style:normal'>{l_common}</span>"
                if l_common else ""
            )
            l_badge = f"<span class='badge {l_cc}'>{l_conf}%</span>" if l_conf is not None else ""
            logged_cell = f"<i>{l_name}</i>{l_common_html}<br>{l_badge}"

        rows.append(
            f'<tr class="{ood_cls}">'
            f'<td style="text-align:center;color:var(--sub)">{st["n_images"]}</td>'
            f'<td><img class="thumb" src="{img_rel}" loading="lazy"></td>'
            f'<td class="species-name">{st["top_name"]}{common_html}</td>'
            f'<td>'
            f'  <div class="bar-wrap">'
            f'    <div class="bar {cc}" style="width:{bar_w}px"></div>'
            f'    <span class="badge {cc}">{badge}</span>'
            f'  </div>'
            f'</td>'
            f'<td style="font-size:12px">{logged_cell}</td>'
            f'</tr>'
        )
    return "\n".join(rows)


def _session_card(s: dict, images_base: Path, report_path: Path) -> str:
    cc    = _conf_class(s["final_conf"])
    badge = "OOD" if s["final_ood"] else f"{s['final_conf']}%"
    match_icon = "✓" if s["match"] else "✗"
    match_color = "var(--high)" if s["match"] else "var(--low)"

    header = (
        f'<div class="card-header">'
        f'  <span class="card-sid">{s["session_id"]}</span>'
        f'  <span class="card-logged"><i>{s["logged_species"]}</i></span>'
        f'  <span class="badge {cc}">{badge}</span>'
        f'  <span style="color:{match_color};font-weight:700;font-size:14px">{match_icon}</span>'
        f'  <span class="card-arrow">▶</span>'
        f'</div>'
    )

    step_rows = _step_rows(s["steps"], images_base, report_path)

    body = (
        f'<div class="card-body">'
        + _spark(s["steps"])
        + '<table class="timeline-table">'
        + '<thead><tr>'
        + '<th style="width:40px;text-align:center">#</th>'
        + '<th style="width:90px">Image</th>'
        + '<th>Re-inference</th>'
        + '<th>Confidence</th>'
        + '<th>Live app (logged)</th>'
        + '</tr></thead>'
        + f'<tbody>{step_rows}</tbody>'
        + '</table></div>'
    )

    return f'<div class="card">{header}{body}</div>'


def build_html(sessions: list[dict], n_species: int, images_dir: Path, out_path: Path) -> None:
    n_correct = sum(1 for s in sessions if s["match"])
    n_images  = sum(s["n_images"] for s in sessions)

    summary_rows  = "\n".join(_summary_row(s) for s in sessions)
    session_cards = "\n".join(_session_card(s, images_dir, out_path) for s in sessions)

    html = _HTML_TEMPLATE.format(
        date          = datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_sessions    = len(sessions),
        n_images      = n_images,
        n_species     = n_species,
        n_correct     = n_correct,
        summary_rows  = summary_rows,
        session_cards = session_cards,
    )

    out_path.write_text(html, encoding="utf-8")
    print(f"\nReport saved -> {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images",    default="results/session_images_20260528",
                    help="Folder containing per-session subdirectories")
    ap.add_argument("--db",        default="results/species.db",
                    help="Path to species.db copied from RPi")
    ap.add_argument("--out",       default="results/session_inference_report.html",
                    help="Output HTML report path")
    ap.add_argument("--from-json", default=None,
                    help="Skip inference; load existing results JSON and only rebuild HTML")
    ap.add_argument("--log",       default="results/session_log.jsonl",
                    help="session_log.jsonl from the device (adds live-app predictions)")
    args = ap.parse_args()

    root       = Path(__file__).resolve().parent.parent
    images_dir = (root / args.images).resolve()
    out_path   = (root / args.out).resolve()

    if args.from_json:
        json_path = (root / args.from_json).resolve()
        print(f"Loading results from {json_path} ...")
        data      = json.loads(json_path.read_text(encoding="utf-8"))
        sessions  = data["sessions"]
        n_species = data["n_species"]

        # Enrich with common names from DB if not already present
        db_path = (root / args.db).resolve()
        if db_path.exists():
            db = BambooDatabase(db_path=db_path)
            _names = {r["id"]: r for r in
                      [db.get_species_by_id(sid) for sid in db.get_all_prototypes()]
                      if r}
            db.close()
            for s in sessions:
                for step in s["steps"]:
                    if "top_common" not in step:
                        info = _names.get(step.get("top_id"), {})
                        step["top_common"] = info.get("common_name", "") if not step.get("ood") else ""
                    for r in step.get("all_results", []):
                        if "common" not in r:
                            r["common"] = _names.get(r["id"], {}).get("common_name", "")
                # propagate final_common from last step
                if "final_common" not in s:
                    last = s["steps"][-1] if s["steps"] else {}
                    s["final_common"] = last.get("top_common", "")

        # Enrich with live-app predictions from session log
        log_path = (root / args.log).resolve()
        if log_path.exists():
            log_lookup = load_session_log(log_path)
            for s in sessions:
                sid = s["session_id"]
                for step in s["steps"]:
                    if "logged_name" not in step:
                        logged = log_lookup.get(sid, {}).get(step["n_images"], {})
                        step["logged_name"]   = logged.get("name", "")
                        step["logged_common"] = logged.get("common", "")
                        step["logged_conf"]   = logged.get("conf_pct", None)
                        step["logged_ood"]    = logged.get("ood", False)
    else:
        db_path             = (root / args.db).resolve()
        sessions, n_species = run_sessions(images_dir, db_path)
        json_path = out_path.with_suffix(".json")
        json_path.write_text(
            json.dumps({"n_species": n_species, "sessions": sessions}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"JSON saved  -> {json_path}")

    build_html(sessions, n_species, images_dir, out_path)

    correct = sum(1 for s in sessions if s["match"])
    print(f"\nDone. {correct}/{len(sessions)} sessions matched the logged species label.")


if __name__ == "__main__":
    main()
