"""On-device scalability benchmark for BamboID — run this on the Raspberry Pi CM5.

Validates two scenarios at the target deployment scale of 100 species × 300
registered images per species (30,000 stored embeddings of dimension d = 384):

  1. REGISTRATION-TIME SCALABILITY
     Measures the time to load all prototypes from the SQLite store and fit a
     fresh LP head (100 Adam steps), which is the full cost incurred on the
     device whenever a new species is registered or an existing one is updated.

  2. QUERY-TIME SCALABILITY
     Measures the per-query cost of a session in which the user progressively
     adds up to 50 query images against the trained LP head. Each step mirrors
     the deployed identify_from_embeddings() flow: accumulate embeddings, mean +
     L2-renorm, single LP forward pass. The LP head is cached (not retrained
     between queries within a session).

Both scenarios are run 5 independent times. Mean and standard deviation are
reported for each. A synthetic SQLite database populated with random unit-sphere
vectors (d = 384) is used so the benchmark is self-contained and results are
independent of which real species happen to be registered at run time; the LP
training and loading costs are data-agnostic and depend only on N, C, and d.

Usage (on RPi CM5, from the script's directory or any location):
    python bench_scalability_rpi.py
    python bench_scalability_rpi.py --species 100 --images 300 --queries 50 --runs 5
    python bench_scalability_rpi.py --out /home/rpi/results/scalability_results.json

Dependencies (must be available in the app venv):
    torch  numpy  (sqlite3 is stdlib)
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Defaults matching the paper's target scenario ─────────────────────────────
DEFAULT_C       = 100    # registered species
DEFAULT_K       = 300    # registered images per species
DEFAULT_Q_MAX   = 50     # maximum query images in one session
DEFAULT_RUNS    = 5      # independent timing trials
FEAT_DIM        = 384    # DINO ViT-S+/16 embedding dimension
LP_STEPS        = 100    # Adam gradient steps (matches deployed _LP_STEPS)
LP_LR           = 0.01
LP_WD           = 1e-3
BUDGET_S        = 30.0   # 30-second system budget


# ── Synthetic DB helpers ───────────────────────────────────────────────────────

def _rand_unit(shape) -> np.ndarray:
    v = np.random.randn(*shape).astype(np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norms, 1e-8)


def build_synthetic_db(db_path: str, C: int, k: int) -> None:
    """Populate a fresh SQLite DB with C species × k random unit-sphere embeddings."""
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS species (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            scientific_name TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS prototypes (
            species_id INTEGER PRIMARY KEY REFERENCES species(id) ON DELETE CASCADE,
            embedding  BLOB NOT NULL
        );
    """)
    np.random.seed(0)
    for i in range(C):
        cur = conn.execute(
            "INSERT INTO species (scientific_name) VALUES (?)",
            (f"Synthetic species {i:04d}",),
        )
        sid = cur.lastrowid
        emb = _rand_unit((k, FEAT_DIM))   # (k, 384)
        buf = io.BytesIO()
        np.save(buf, emb)
        conn.execute(
            "INSERT INTO prototypes (species_id, embedding) VALUES (?, ?)",
            (sid, buf.getvalue()),
        )
    conn.commit()
    conn.close()


def load_prototypes(db_path: str) -> dict:
    """Load all prototypes from the DB — replicates BambooDatabase.get_all_prototypes()."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT species_id, embedding FROM prototypes").fetchall()
    conn.close()
    return {row[0]: np.load(io.BytesIO(row[1])) for row in rows}


# ── LP training — identical logic to hardware/bamboo/model.py:_train_lp() ─────

def train_lp(sup_emb: torch.Tensor, sup_label: torch.Tensor,
             n_way: int, feat_dim: int) -> nn.Linear:
    head = nn.Linear(feat_dim, n_way)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(head.parameters(), lr=LP_LR, weight_decay=LP_WD)
    head.train()
    for _ in range(LP_STEPS):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(sup_emb), sup_label).backward()
        opt.step()
    head.eval()
    return head


def prototypes_to_tensors(prototypes: dict):
    """Assemble (sup_emb, sup_label, n_way) — mirrors model._build_support()."""
    ids = sorted(prototypes.keys())
    rows, labels = [], []
    for class_idx, sid in enumerate(ids):
        proto = prototypes[sid]
        if proto.ndim == 1:
            proto = proto.reshape(1, -1)
        rows.append(proto)
        labels.extend([class_idx] * len(proto))
    sup_np = np.vstack(rows)
    sup_emb   = torch.tensor(sup_np,     dtype=torch.float32)
    sup_label = torch.tensor(labels,     dtype=torch.long)
    return sup_emb, sup_label, len(ids)


# ── Benchmarks ────────────────────────────────────────────────────────────────

def bench_registration(db_path: str, runs: int) -> dict:
    """Time: load all prototypes from DB + fit LP. Repeated `runs` times."""
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()

        # Load from SQLite (same path as deployed get_all_prototypes)
        prototypes = load_prototypes(db_path)

        # Assemble tensors and fit LP (same path as deployed _get_or_train_lp)
        torch.manual_seed(42)
        sup_emb, sup_label, n_way = prototypes_to_tensors(prototypes)
        train_lp(sup_emb, sup_label, n_way, FEAT_DIM)

        times_ms.append((time.perf_counter() - t0) * 1000)

    return {
        "mean_ms":   round(mean(times_ms),  2),
        "std_ms":    round(stdev(times_ms), 2),
        "runs":      runs,
        "times_ms":  [round(t, 2) for t in times_ms],
        "within_budget": all(t < BUDGET_S * 1000 for t in times_ms),
    }


def bench_query_session(head: nn.Linear, runs: int, q_max: int) -> dict:
    """
    Time a full session of q_max accumulated query images.
    Mirrors identify_from_embeddings(): mean → L2 renorm → LP forward.
    The head is fixed (cached); q_max random query embeddings are pre-drawn.
    """
    np.random.seed(1)
    query_embs = _rand_unit((q_max, FEAT_DIM))
    times_ms = []

    for _ in range(runs):
        t0 = time.perf_counter()

        q_mean = query_embs.mean(axis=0)
        norm = float(np.linalg.norm(q_mean))
        if norm > 0:
            q_mean = q_mean / norm

        q_t = torch.tensor(q_mean, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            F.softmax(head(q_t), dim=1)

        times_ms.append((time.perf_counter() - t0) * 1000)

    return {
        "Q":             q_max,
        "mean_ms":       round(mean(times_ms),  4),
        "std_ms":        round(stdev(times_ms), 4),
        "runs":          runs,
        "times_ms":      [round(t, 4) for t in times_ms],
        "within_budget": all(t < BUDGET_S * 1000 for t in times_ms),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", type=int,   default=DEFAULT_C,
                    help="Number of registered species (default: 100)")
    ap.add_argument("--images",  type=int,   default=DEFAULT_K,
                    help="Registered images per species (default: 300)")
    ap.add_argument("--queries", type=int,   default=DEFAULT_Q_MAX,
                    help="Maximum query images per session (default: 50)")
    ap.add_argument("--runs",    type=int,   default=DEFAULT_RUNS,
                    help="Independent timing trials (default: 5)")
    ap.add_argument("--out",     default=None,
                    help="Path to output JSON (default: scalability_results.json next to script)")
    args = ap.parse_args()

    C, k, Q_MAX, RUNS = args.species, args.images, args.queries, args.runs
    N = C * k
    out_path = Path(args.out) if args.out else Path(__file__).parent / "scalability_results.json"

    print(f"== BamboID on-device scalability benchmark ==")
    print(f"   Target: C={C} species, k={k} img/sp, N={N} embeddings, d={FEAT_DIM}")
    print(f"   Query session: up to Q={Q_MAX} images")
    print(f"   Runs: {RUNS} | LP steps: {LP_STEPS} | Budget: {BUDGET_S}s\n")

    # ── Build synthetic DB ───────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    print(f"Building synthetic DB ({C} species × {k} images = {N} embeddings) ...")
    build_synthetic_db(db_path, C, k)
    print(f"DB ready: {db_path}\n")

    # ── Benchmark 1: Registration ────────────────────────────────────────────
    print(f"[ 1/2 ] Registration: load DB + fit LP  ({RUNS} runs)")
    reg = bench_registration(db_path, RUNS)
    print(f"        mean={reg['mean_ms']:.1f} ms   std={reg['std_ms']:.1f} ms"
          f"   within 30s budget: {reg['within_budget']}")

    # ── Pre-train LP once for query benchmark ────────────────────────────────
    print(f"\nPre-training LP for query benchmark ...")
    prototypes = load_prototypes(db_path)
    torch.manual_seed(42)
    sup_emb, sup_label, n_way = prototypes_to_tensors(prototypes)
    head = train_lp(sup_emb, sup_label, n_way, FEAT_DIM)
    print(f"LP head ready  ({n_way}-way, trained on {len(sup_label)} embeddings)\n")

    # ── Benchmark 2: Query session ───────────────────────────────────────────
    print(f"[ 2/2 ] Query session: Q={Q_MAX}  ({RUNS} runs)")
    session = bench_query_session(head, RUNS, Q_MAX)
    print(f"        Q={session['Q']}  mean={session['mean_ms']:.4f} ms"
          f"   std={session['std_ms']:.4f} ms"
          f"   within budget: {session['within_budget']}")

    # ── Save results ─────────────────────────────────────────────────────────
    payload = {
        "config": {
            "C": C, "k": k, "N": N,
            "feat_dim": FEAT_DIM,
            "lp_steps": LP_STEPS,
            "lp_lr":    LP_LR,
            "lp_wd":    LP_WD,
            "q_max":    Q_MAX,
            "runs":     RUNS,
            "budget_s": BUDGET_S,
        },
        "registration": reg,
        "query_session": session,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nResults saved -> {out_path}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n-- Summary ----------------------------------------------------------")
    print(f"  Registration (C={C}, k={k}, N={N}):")
    print(f"    {reg['mean_ms']:.1f} ms mean  ±{reg['std_ms']:.1f} ms  "
          f"({'PASS' if reg['within_budget'] else 'FAIL'} < {BUDGET_S}s budget)")
    print(f"  Query session (Q={Q_MAX}, C={C}):")
    print(f"    {session['mean_ms']:.4f} ms mean  ±{session['std_ms']:.4f} ms  "
          f"({'PASS' if session['within_budget'] else 'FAIL'} < {BUDGET_S}s budget)")

    # Clean up temp DB
    Path(db_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
