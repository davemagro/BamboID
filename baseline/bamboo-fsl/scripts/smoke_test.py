"""Smoke test — validates all pipelines end-to-end with minimal data.

Runs in four phases so fine-tuned eval can use the checkpoints saved by
transfer training:

  Phase 1 — Classical training (Exp 1)
  Phase 2 — Transfer fine-tuning, saves backbone_best.pt (Exp 2a)
  Phase 3 — Off-the-shelf FSL eval (Exp 2b, no checkpoint needed)
  Phase 4 — Fine-tuned FSL eval (Exp 2b, uses Phase 2 checkpoints)

Phase 4 is skipped per-backbone if its Phase 2 run failed (no checkpoint).

Usage::

    # Run from the bamboo-fsl/ directory.
    python scripts/smoke_test.py --dataset-root /path/to/data/bamboo

    # Skip DINO (no internet / slow ~300 MB download on first run)
    python scripts/smoke_test.py --dataset-root /path/to/data/bamboo --skip-dino

Exit code 0 = all ran phases passed, 1 = something failed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

# Checkpoint paths written by Phase 2 runs (relative to ROOT)
CKPT_RESNET50 = ROOT / "checkpoints" / "smoke_transfer_resnet50" / "backbone_best.pt"
CKPT_DINO     = ROOT / "checkpoints" / "smoke_transfer_dino"     / "backbone_best.pt"


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

class Result:
    def __init__(self, name: str, passed: bool, elapsed: float, skipped: bool = False):
        self.name = name
        self.passed = passed
        self.elapsed = elapsed
        self.skipped = skipped


def run(name: str, cmd: list[str]) -> Result:
    t = time.time()
    print(f"\n{'='*62}")
    print(f"  {name}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*62}")
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t
    passed = result.returncode == 0
    print(f"\n  [{'PASS' if passed else 'FAIL'}] {elapsed:.1f}s")
    return Result(name, passed, elapsed)


def skip(name: str, reason: str) -> Result:
    print(f"\n  [SKIP] {name}")
    print(f"         Reason: {reason}")
    return Result(name, passed=True, elapsed=0.0, skipped=True)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline builder
# ─────────────────────────────────────────────────────────────────────────────

def build_phases(dataset_root: str, skip_dino: bool) -> dict[str, list[tuple[str, list[str] | None, str | None]]]:
    """Return ordered phases. Each entry is (name, cmd, skip_reason_or_None)."""
    root_flag = [f"dataset.root={dataset_root}"] if dataset_root else []

    train_common = [
        "dataset.cache_in_memory=false",
        "training.early_stopping.enabled=false",
        "training.checkpoint.save_every_n_epochs=0",
        *root_flag,
    ]
    eval_common = ["dataset.cache_in_memory=false", *root_flag]

    # ── Phase 1: Classical training ───────────────────────────────────────
    phase1 = [
        (
            "Exp1 | classical training resnet18 (2 epochs)",
            [
                PYTHON, "scripts/train_classical.py",
                "--config-name=config_classical_laptop",
                "experiment_name=smoke_classical",
                "training.n_epochs=2",
                "training.batch_size=16",
                "training.val_episodes=3",
                *train_common,
            ],
            None,
        ),
    ]

    # ── Phase 2: Transfer fine-tuning ─────────────────────────────────────
    phase2 = [
        (
            "Exp2a | transfer fine-tune ResNet-50 (2 epochs)",
            [
                PYTHON, "scripts/train_transfer.py",
                "--config-name=config_transfer_laptop",
                "experiment_name=smoke_transfer_resnet50",
                "training.n_epochs=2",
                "training.batch_size=16",
                "training.val_episodes=3",
                *train_common,
            ],
            None,
        ),
        (
            "Exp2a | transfer fine-tune DINO ViT-S (2 epochs, needs internet)",
            None if skip_dino else [
                PYTHON, "scripts/train_transfer.py",
                "--config-name=config_transfer_laptop",
                "model=dino_vits",
                "experiment_name=smoke_transfer_dino",
                "training.n_epochs=2",
                "training.batch_size=4",
                "training.val_episodes=3",
                *train_common,
            ],
            "--skip-dino was set" if skip_dino else None,
        ),
    ]

    # ── Phase 3: Off-the-shelf FSL eval ───────────────────────────────────
    phase3 = [
        (
            "Exp2b | ResNet-50 off-the-shelf + SimpleShot (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "experiment_name=smoke_eval_r50_ots_ss",
                "evaluation.n_episodes=5",
                *eval_common,
            ],
            None,
        ),
        (
            "Exp2b | ResNet-50 off-the-shelf + LinearProbe (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "evaluation=linear_probe_laptop",
                "experiment_name=smoke_eval_r50_ots_lp",
                "evaluation.n_episodes=5",
                "evaluation.probe_n_steps=5",
                *eval_common,
            ],
            None,
        ),
        (
            "Exp2b | DINO off-the-shelf + SimpleShot (5 eps)",
            None if skip_dino else [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "model=dino_vits",
                "experiment_name=smoke_eval_dino_ots_ss",
                "evaluation.n_episodes=5",
                *eval_common,
            ],
            "--skip-dino was set" if skip_dino else None,
        ),
        (
            "Exp2b | DINO off-the-shelf + LinearProbe (5 eps)",
            None if skip_dino else [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "model=dino_vits",
                "evaluation=linear_probe_laptop",
                "experiment_name=smoke_eval_dino_ots_lp",
                "evaluation.n_episodes=5",
                "evaluation.probe_n_steps=5",
                *eval_common,
            ],
            "--skip-dino was set" if skip_dino else None,
        ),
    ]

    # ── Phase 4: Fine-tuned FSL eval (checkpoint paths determined at runtime)
    # These are built dynamically after Phase 2 runs — see main().
    phase4_resnet50 = [
        (
            "Exp2b | ResNet-50 fine-tuned + SimpleShot (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                f"backbone_checkpoint={CKPT_RESNET50}",
                "experiment_name=smoke_eval_r50_ft_ss",
                "evaluation.n_episodes=5",
                *eval_common,
            ],
        ),
        (
            "Exp2b | ResNet-50 fine-tuned + LinearProbe (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                f"backbone_checkpoint={CKPT_RESNET50}",
                "evaluation=linear_probe_laptop",
                "experiment_name=smoke_eval_r50_ft_lp",
                "evaluation.n_episodes=5",
                "evaluation.probe_n_steps=5",
                *eval_common,
            ],
        ),
    ]
    phase4_dino = [
        (
            "Exp2b | DINO fine-tuned + SimpleShot (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "model=dino_vits",
                f"backbone_checkpoint={CKPT_DINO}",
                "experiment_name=smoke_eval_dino_ft_ss",
                "evaluation.n_episodes=5",
                *eval_common,
            ],
        ),
        (
            "Exp2b | DINO fine-tuned + LinearProbe (5 eps)",
            [
                PYTHON, "scripts/eval_fsl.py",
                "--config-name=config_eval_fsl_laptop",
                "model=dino_vits",
                f"backbone_checkpoint={CKPT_DINO}",
                "evaluation=linear_probe_laptop",
                "experiment_name=smoke_eval_dino_ft_lp",
                "evaluation.n_episodes=5",
                "evaluation.probe_n_steps=5",
                *eval_common,
            ],
        ),
    ]

    return {
        "phase1": phase1,
        "phase2": phase2,
        "phase3": phase3,
        "phase4_resnet50": phase4_resnet50,
        "phase4_dino": phase4_dino,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test all experiment pipelines.")
    parser.add_argument(
        "--dataset-root", default="",
        help="Absolute path to bamboo dataset root. Defaults to 'data/bamboo' relative to cwd.",
    )
    parser.add_argument(
        "--skip-dino", action="store_true",
        help="Skip all DINO pipelines (requires internet + ~300 MB download on first run).",
    )
    args = parser.parse_args()

    phases = build_phases(args.dataset_root, args.skip_dino)
    all_results: list[Result] = []

    def run_phase(label: str, entries: list[tuple]) -> dict[str, bool]:
        """Run a phase. Returns {name: passed} for each entry."""
        print(f"\n{'#'*62}")
        print(f"  {label}")
        print(f"{'#'*62}")
        passed_map: dict[str, bool] = {}
        for name, cmd, skip_reason in entries:
            if skip_reason is not None:
                r = skip(name, skip_reason)
            else:
                r = run(name, cmd)
            all_results.append(r)
            passed_map[name] = r.passed
        return passed_map

    # Phase 1
    run_phase("PHASE 1 — Classical training", phases["phase1"])

    # Phase 2 — track which transfer runs succeeded
    p2_results = run_phase("PHASE 2 — Transfer fine-tuning (saves backbone checkpoints)", phases["phase2"])
    resnet50_transfer_ok = all(v for k, v in p2_results.items() if "ResNet-50" in k)
    dino_transfer_ok     = all(v for k, v in p2_results.items() if "DINO" in k)

    # Phase 3
    run_phase("PHASE 3 — Off-the-shelf FSL evaluation", phases["phase3"])

    # Phase 4 — only run if Phase 2 produced the checkpoint
    print(f"\n{'#'*62}")
    print(f"  PHASE 4 — Fine-tuned FSL evaluation (depends on Phase 2)")
    print(f"{'#'*62}")

    for name, cmd in phases["phase4_resnet50"]:
        if not resnet50_transfer_ok or not CKPT_RESNET50.exists():
            reason = (
                f"Phase 2 ResNet-50 transfer failed"
                if not resnet50_transfer_ok
                else f"checkpoint not found: {CKPT_RESNET50}"
            )
            all_results.append(skip(name, reason))
        else:
            all_results.append(run(name, cmd))

    for name, cmd in phases["phase4_dino"]:
        if args.skip_dino:
            all_results.append(skip(name, "--skip-dino was set"))
        elif not dino_transfer_ok or not CKPT_DINO.exists():
            reason = (
                "Phase 2 DINO transfer failed"
                if not dino_transfer_ok
                else f"checkpoint not found: {CKPT_DINO}"
            )
            all_results.append(skip(name, reason))
        else:
            all_results.append(run(name, cmd))

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("  SMOKE TEST SUMMARY")
    print(f"{'='*62}")

    failed = [r for r in all_results if not r.passed and not r.skipped]
    skipped = [r for r in all_results if r.skipped]
    passed = [r for r in all_results if r.passed and not r.skipped]

    for r in all_results:
        if r.skipped:
            mark, tag = "-", "SKIP"
        elif r.passed:
            mark, tag = "v", "PASS"
        else:
            mark, tag = "x", "FAIL"
        print(f"  {mark} [{tag}] {r.elapsed:5.1f}s  {r.name}")

    print(f"{'='*62}")
    print(f"  Passed: {len(passed)}  Failed: {len(failed)}  Skipped: {len(skipped)}")
    print(f"{'='*62}")

    if not failed:
        print("  ALL ACTIVE PIPELINES PASSED — safe to deploy to server.")
        print()
        print("  Sanity-check on laptop (verify actual learning):")
        print("    python scripts/train_classical.py --config-name=config_classical_laptop")
        print("    python scripts/train_transfer.py  --config-name=config_transfer_laptop")
        print("    python scripts/eval_fsl.py        --config-name=config_eval_fsl_laptop")
    else:
        print("  FAILURES DETECTED — fix before deploying to server:")
        for r in failed:
            print(f"    x {r.name}")
    print(f"{'='*62}\n")

    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
