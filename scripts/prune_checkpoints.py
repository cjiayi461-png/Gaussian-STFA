#!/usr/bin/env python3
"""Safe dry-run-by-default pruner for redundant per-epoch checkpoints in Gaussian-STFA work_dirs.

Strictly preserves:
- Any best_*.pth
- The highest (final) epoch_*.pth in each run directory
- Protected milestone epochs (default: 30, 40, 95)
- Whatever last_checkpoint points to
"""
import argparse
import csv
import re
from pathlib import Path

EPOCH_RE = re.compile(r"^epoch_(\d+)\.pth$")


def scan_work_root(root: Path, keep_epochs: set[int]):
    plan = []
    if not root.exists():
        return plan
    # Group by parent directory containing *.pth
    dirs = sorted({p.parent for p in root.rglob("*.pth")})
    for d in dirs:
        pths = sorted(d.glob("*.pth"))
        last_target = None
        lc = d / "last_checkpoint"
        if lc.exists():
            try:
                last_target = Path(lc.read_text(encoding="utf-8").strip()).name
            except Exception:
                last_target = None

        epoch_files = {}
        for p in pths:
            m = EPOCH_RE.match(p.name)
            if m:
                epoch_files[int(m.group(1))] = p
        final_ep = max(epoch_files) if epoch_files else None

        for p in pths:
            size = p.stat().st_size
            m = EPOCH_RE.match(p.name)
            if p.name.startswith("best"):
                action, reason = "KEEP", "best_checkpoint"
            elif last_target and p.name == last_target:
                action, reason = "KEEP", "last_checkpoint"
            elif m:
                ep = int(m.group(1))
                if ep == final_ep:
                    action, reason = "KEEP", "final_epoch"
                elif ep in keep_epochs:
                    action, reason = "KEEP", f"milestone_ep{ep}"
                else:
                    action, reason = "DELETE", "redundant_intermediate_epoch"
            else:
                action, reason = "KEEP", "non_epoch_artifact"
            plan.append({
                "path": str(p),
                "dir": str(d),
                "file": p.name,
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 2),
                "action": action,
                "reason": reason,
            })
    return plan


def main():
    ap = argparse.ArgumentParser(description="Prune redundant epoch_*.pth checkpoints safely.")
    ap.add_argument("root", type=Path, help="Root directory to scan (e.g., work_dirs)")
    ap.add_argument("--keep", type=int, nargs="*", default=[30, 40, 95], help="Milestone epochs to always keep")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional CSV path to write scan/cleanup manifest")
    ap.add_argument("--apply", action="store_true", help="Actually delete files marked DELETE (default is dry-run)")
    args = ap.parse_args()

    plan = scan_work_root(args.root, set(args.keep))
    del_items = [r for r in plan if r["action"] == "DELETE"]
    keep_items = [r for r in plan if r["action"] == "KEEP"]
    reclaim_bytes = sum(r["size_bytes"] for r in del_items)

    print(f"Scanned: {args.root}")
    print(f"Total .pth: {len(plan)} | KEEP: {len(keep_items)} | DELETE: {len(del_items)} | Reclaimable: {reclaim_bytes / (1024**3):.2f} GiB")
    for r in del_items[:20]:
        print(f"  [DELETE] {r['path']} ({r['size_mb']} MiB)")
    if len(del_items) > 20:
        print(f"  ... and {len(del_items) - 20} more")

    if args.apply:
        deleted = 0
        for r in del_items:
            p = Path(r["path"])
            if p.exists():
                p.unlink()
                deleted += 1
                r["applied"] = "deleted"
        print(f"Applied deletion: {deleted} files removed ({reclaim_bytes / (1024**3):.2f} GiB freed).")
    else:
        for r in plan:
            r["applied"] = "dry_run"

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        fields = ["path", "dir", "file", "size_bytes", "size_mb", "action", "reason", "applied"]
        with args.manifest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(plan)
        print(f"Manifest written: {args.manifest}")


if __name__ == "__main__":
    main()
