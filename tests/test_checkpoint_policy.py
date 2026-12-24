"""Verify bounded checkpoint policy in configs/default_runtime.py and prune_checkpoints.py behavior."""
import ast
import importlib.util
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_default_runtime_checkpoint_policy():
    src = (REPO / "configs/default_runtime.py").read_text(encoding="utf-8")
    ns = {}
    exec(compile(src, "default_runtime.py", "exec"), ns)
    ckpt = ns["default_hooks"]["checkpoint"]
    assert ckpt["type"] == "CheckpointHook"
    assert ckpt["interval"] >= 10, f"interval too small: {ckpt}"
    assert ckpt.get("max_keep_ckpts", 0) == 2, f"max_keep_ckpts must be bounded to 2: {ckpt}"
    assert ckpt.get("save_last", True) is True
    assert ckpt.get("save_best") == "precision"


def test_prune_checkpoints_preserves_protected():
    spec = importlib.util.spec_from_file_location("prune_checkpoints", REPO / "scripts/prune_checkpoints.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "gaussian"
        run_dir.mkdir()
        for ep in [1, 2, 10, 20, 30, 35, 40, 45]:
            (run_dir / f"epoch_{ep}.pth").write_bytes(b"x" * 1024)
        (run_dir / "best_precision_epoch_38.pth").write_bytes(b"b" * 1024)
        (run_dir / "last_checkpoint").write_text(str(run_dir / "epoch_45.pth"), encoding="utf-8")

        plan = mod.scan_work_root(Path(td), {30, 40, 95})
        by_name = {r["file"]: r["action"] for r in plan}
        assert by_name["best_precision_epoch_38.pth"] == "KEEP"
        assert by_name["epoch_30.pth"] == "KEEP"
        assert by_name["epoch_40.pth"] == "KEEP"
        assert by_name["epoch_45.pth"] == "KEEP"  # final & last_checkpoint
        for ep in [1, 2, 10, 20, 35]:
            assert by_name[f"epoch_{ep}.pth"] == "DELETE"


if __name__ == "__main__":
    test_default_runtime_checkpoint_policy()
    test_prune_checkpoints_preserves_protected()
    print("CHECKPOINT_POLICY_TESTS_OK")
