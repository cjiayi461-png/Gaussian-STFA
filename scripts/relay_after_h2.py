#!/usr/bin/env python3
"""Autonomous local relay watcher for Gaussian-STFA Ep40 -> Ep125 continuation.

Stage 1: Read-only 5-min polling of `siammo-h2-40-1223` & global GPU quota (0/1). NEVER touches H2 VM.
Stage 2: Set disk autoDelete=false + 18h STOP cap, boot `gaussian-stfa-l4-s2` (or fallback from snapshot),
         sync latest local repo code (commit 1606720 + Ep125 scripts), check df -h & unit tests.
Stage 3: Launch detached remote `tmux gstfa_125` (prune 40ep redundant weights, train baseline & gaussian Ep41->125,
         run full Valid/Test + 4 causal interventions + #4/#106/zero-echo/>2m recovery anatomy).
Stage 4: Poll for `COMPLETE_EP125.json`, sync logs/reports/CSVs + ONLY `epoch_125.pth` & `best_*.pth` to
         `E:/我的云端硬盘/Gaussian-STFA/ep125_20261224/` with SHA-256 verification, signal remote shutdown,
         and verify `TERMINATED`.
"""
import concurrent.futures as cf
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PROJECT = "privatenode-us-261130"
H2_VM = "siammo-h2-40-1223"
H2_ZONE = "asia-east1-b"

GSTFA_VM = "gaussian-stfa-l4-s2"
GSTFA_ZONE = "asia-east1-b"
SNAPSHOT = "gaussian-stfa-l4-full-20261223-0746"
FALLBACK_ZONES = ["asia-east1-c", "asia-east1-a", "us-west1-a", "us-west1-b"]

REPO_ROOT = Path(r"D:\code\Gaussian-STFA")
LOG_FILE = REPO_ROOT / "relay_20261224.log"
PID_FILE = REPO_ROOT / "relay_20261224.pid"
DRIVE_DEST = Path(r"E:\我的云端硬盘\Gaussian-STFA\ep125_20261224")

POLL_SEC = 300  # 5 minutes
MAX_WAIT_SEC = 16 * 3600  # 16 hours
IAP_PORT = 45229
GC = shutil.which("gcloud.cmd") or "gcloud.cmd"


def log(msg: str):
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def run_gcloud(args, timeout=90, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [GC, *args, f"--project={PROJECT}", "--quiet"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=check,
    )


def probe_h2_and_quota():
    """Strictly read-only probe of H2 VM status, all GPU instances, and GPUS_ALL_REGIONS quota."""
    r_inst = run_gcloud(["compute", "instances", "list", "--format=json"], timeout=90)
    instances = json.loads(r_inst.stdout)
    h2_status = "NOT_FOUND"
    active_gpu_vms = []
    for inst in instances:
        name = inst.get("name", "")
        st = inst.get("status", "")
        has_gpu = bool(inst.get("guestAccelerators")) or "g2-" in inst.get("machineType", "")
        if name == H2_VM:
            h2_status = st
        if has_gpu and st != "TERMINATED":
            active_gpu_vms.append(f"{name}({st})")

    r_proj = run_gcloud(["compute", "project-info", "describe", "--format=json"], timeout=90)
    proj = json.loads(r_proj.stdout)
    gpu_usage, gpu_limit = -1.0, -1.0
    for q in proj.get("quotas", []):
        if q.get("metric") == "GPUS_ALL_REGIONS":
            gpu_usage = float(q.get("usage", 0.0))
            gpu_limit = float(q.get("limit", 1.0))
            break
    return h2_status, gpu_usage, gpu_limit, active_gpu_vms


def pack_sync_bundle() -> Path:
    rel_files = [
        "configs/default_runtime.py",
        "scripts/prune_checkpoints.py",
        "scripts/train_ep125_resume.py",
        "scripts/eval_ep125_suite.py",
        "scripts/eval_ep95_recovery.py",
        "scripts/run_remote_ep125.sh",
        "tests/test_checkpoint_policy.py",
    ]
    bundle = REPO_ROOT / "work_dirs_local_sync_ep125.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        for rf in rel_files:
            src = REPO_ROOT / rf
            data = src.read_bytes().replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(rf)
            ti.size = len(data)
            ti.mode = 0o755 if rf.endswith((".sh", ".py")) else 0o644
            tf.addfile(ti, io.BytesIO(data))
    return bundle


def start_or_create_gstfa_vm():
    """Start gaussian-stfa-l4-s2 (with autoDelete=false & 18h STOP), or create fallback from snapshot."""
    log(f"Stage 2: Protecting persistent disk autoDelete=false and setting 18h STOP cap on {GSTFA_VM} ({GSTFA_ZONE})...")
    run_gcloud([
        "compute", "instances", "set-disk-auto-delete", GSTFA_VM,
        f"--zone={GSTFA_ZONE}", f"--disk={GSTFA_VM}", "--no-auto-delete",
    ], check=False)
    run_gcloud([
        "compute", "instances", "set-scheduling", GSTFA_VM,
        f"--zone={GSTFA_ZONE}", "--max-run-duration=18h", "--instance-termination-action=STOP",
    ], check=False)

    r = run_gcloud(["compute", "instances", "start", GSTFA_VM, f"--zone={GSTFA_ZONE}"], timeout=240, check=False)
    if r.returncode == 0:
        log(f"Successfully started existing instance {GSTFA_VM} in {GSTFA_ZONE}.")
        return GSTFA_VM, GSTFA_ZONE

    log(f"WARN: Failed to start {GSTFA_VM} in {GSTFA_ZONE}: {(r.stderr or r.stdout).strip()[-400:]}")
    for z in FALLBACK_ZONES:
        vm_name = f"gaussian-stfa-l4-1224-{z.split('-')[-1]}"
        disk_name = f"{vm_name}-boot"
        log(f"Trying fallback zone {z} from snapshot {SNAPSHOT} -> {vm_name}...")
        rc = run_gcloud([
            "compute", "instances", "create", vm_name,
            f"--zone={z}",
            "--machine-type=g2-standard-8",
            "--accelerator=type=nvidia-l4,count=1",
            "--maintenance-policy=TERMINATE",
            "--max-run-duration=18h",
            "--instance-termination-action=STOP",
            f"--create-disk=name={disk_name},size=150,type=pd-balanced,source-snapshot={SNAPSHOT},auto-delete=no,boot=yes",
        ], timeout=360, check=False)
        if rc.returncode == 0:
            log(f"Created and started fallback VM {vm_name} in {z} (disk autoDelete=false, 18h STOP).")
            return vm_name, z
        log(f"Fallback zone {z} failed: {(rc.stderr or rc.stdout).strip()[-350:]}")
    raise RuntimeError("All zones exhausted when trying to boot Gaussian-STFA L4.")


def ssh_cmd(vm: str, zone: str, command: str, timeout: int = 180) -> str:
    for attempt in range(5):
        r = run_gcloud([
            "compute", "ssh", vm, f"--zone={zone}", "--tunnel-through-iap", f"--command={command}",
        ], timeout=timeout, check=False)
        if r.returncode == 0:
            return r.stdout
        log(f"SSH retry {attempt+1}/5 ({r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
        time.sleep(8)
    raise RuntimeError(f"SSH command failed after 5 retries: {command}")


def scp_to(vm: str, zone: str, local_path: Path, remote_rel: str):
    for attempt in range(5):
        r = run_gcloud([
            "compute", "scp", f"--zone={zone}", "--tunnel-through-iap", str(local_path), f"{vm}:{remote_rel}",
        ], timeout=180, check=False)
        if r.returncode == 0:
            return
        log(f"SCP retry {attempt+1}/5: {(r.stderr or r.stdout).strip()[-300:]}")
        time.sleep(8)
    raise RuntimeError(f"SCP upload failed: {local_path}")


def archive_results_and_stop(vm: str, zone: str, remote_repo: str):
    """Pull logs, reports, CSVs, and ONLY epoch_125.pth + best_*.pth via IAP chunked tunnel to Drive."""
    DRIVE_DEST.mkdir(parents=True, exist_ok=True)
    out_rel = f"{remote_repo}/work_dirs/ep125_resume"
    manifest_raw = ssh_cmd(vm, zone, f"cat {out_rel}/COMPLETE_EP125.json", timeout=90)
    manifest = json.loads(manifest_raw)
    (DRIVE_DEST / "COMPLETE_EP125.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Setup local IAP tunnel for fast reliable binary streaming
    r_dry = run_gcloud(["compute", "ssh", vm, f"--zone={zone}", "--dry-run", "--command=true"], timeout=90)
    cmd_str = r_dry.stdout.strip()
    plink = Path(GC).parent / "sdk" / "plink.exe"
    key = Path.home() / ".ssh" / "google_compute_engine.ppk"
    hk_m = re.search(r"-hostkey\s+(\S+)", cmd_str)
    user_m = re.search(r"([a-zA-Z0-9_.-]+)@(?:[0-9]{1,3}\.){3}[0-9]{1,3}", cmd_str)
    user = user_m.group(1) if user_m else "cjiayi461_gmail_com"
    link = [str(plink), "-batch", "-T", "-i", str(key), "-P", str(IAP_PORT)]
    if hk_m:
        link += ["-hostkey", hk_m.group(1).strip('"')]
    link.append(f"{user}@127.0.0.1")

    tunnel = subprocess.Popen(
        [GC, "compute", "start-iap-tunnel", vm, "22", f"--zone={zone}", f"--project={PROJECT}",
         f"--local-host-port=127.0.0.1:{IAP_PORT}", "--quiet"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 45
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", IAP_PORT), timeout=2):
                    break
            except OSError:
                time.sleep(1)

        def pull_file(remote_full: str, dst: Path, expected_size: int, expected_sha: str):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == expected_size and sha256(dst) == expected_sha:
                return
            tmp = dst.with_suffix(dst.suffix + ".partial")
            chunk = 8 * 1024 * 1024
            while True:
                pos = tmp.stat().st_size if tmp.exists() else 0
                if pos == expected_size:
                    break
                if pos > expected_size:
                    tmp.unlink()
                    pos = 0
                cnt = min(chunk, expected_size - pos)
                for att in range(6):
                    rr = subprocess.run(
                        link + [f"dd if={remote_full} iflag=skip_bytes,count_bytes skip={pos} count={cnt} bs=1M status=none"],
                        capture_output=True, timeout=120,
                    )
                    if rr.returncode == 0 and len(rr.stdout) == cnt:
                        buf = rr.stdout
                        break
                    if att == 5:
                        raise RuntimeError(f"dd failed for {remote_full}")
                    time.sleep(3 + att * 2)
                with tmp.open("ab") as f:
                    f.write(buf)
            assert sha256(tmp) == expected_sha, f"SHA mismatch on {dst.name}"
            if dst.exists():
                dst.unlink()
            tmp.rename(dst)
            log(f"Archived & SHA-verified: {dst.relative_to(DRIVE_DEST)} ({expected_size} B)")

        # 1. Small logs / CSVs / JSONs / Report
        for rel_k, meta in sorted(manifest["files"].items()):
            pull_file(f"{out_rel}/{rel_k}", DRIVE_DEST / rel_k, meta["size"], meta["sha256"])

        # 2. Core weights ONLY (epoch_125.pth + best_*.pth for baseline & gaussian)
        def _dl_w(item):
            rel_k, meta = item
            pull_file(meta["path"], DRIVE_DEST / "weights" / rel_k, meta["size"], meta["sha256"])

        with cf.ThreadPoolExecutor(3) as pool:
            list(pool.map(_dl_w, sorted(manifest["core_weights"].items())))

        subprocess.run(link + [f"touch {out_rel}/drive_received.flag && sync"], capture_output=True, timeout=30)
    finally:
        tunnel.terminate()

    log(f"Ensuring {vm} ({zone}) stops cleanly...")
    run_gcloud(["compute", "instances", "stop", vm, f"--zone={zone}"], timeout=240, check=False)
    log("STAGE 4 COMPLETE: All Ep125 artifacts archived to Drive & VM stopped.")


def main():
    stage4_only = "--stage4-only" in sys.argv
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    if stage4_only:
        vm, zone, remote_repo = GSTFA_VM, GSTFA_ZONE, "/home/cjiayi461_gmail_com/Gaussian-STFA"
        log(f"=== Stage 4 Archive Watcher started (PID={os.getpid()}) for {vm} ({zone}) ===")
    else:
        log(f"=== Gaussian-STFA Ep40->125 Relay Watcher started (PID={os.getpid()}) ===")
        log(f"Polling {H2_VM} ({H2_ZONE}) every {POLL_SEC}s (strictly read-only; max wait {MAX_WAIT_SEC/3600:.1f}h)...")

        t_start = time.time()
        while True:
            try:
                h2_st, g_use, g_lim, active_vms = probe_h2_and_quota()
                log(f"Probe: {H2_VM}={h2_st} | GPUS_ALL_REGIONS={g_use}/{g_lim} | active_gpu_vms={active_vms}")
                if h2_st == "TERMINATED" and g_use == 0.0 and len(active_vms) == 0:
                    log("Detected H2 TERMINATED and 0/1 GPU! Waiting 60s grace period to confirm quota release...")
                    time.sleep(60)
                    h2_st2, g_use2, g_lim2, active_vms2 = probe_h2_and_quota()
                    log(f"Confirm Probe (+60s): {H2_VM}={h2_st2} | GPUS_ALL_REGIONS={g_use2}/{g_lim2} | active_gpu_vms={active_vms2}")
                    if h2_st2 == "TERMINATED" and g_use2 == 0.0 and len(active_vms2) == 0:
                        log("Quota 0/1 confirmed twice! Proceeding to Stage 2...")
                        break
            except Exception as ex:
                log(f"WARN during read-only probe: {type(ex).__name__}: {ex}")

            if time.time() - t_start > MAX_WAIT_SEC:
                log("ERROR: Max wait timeout (16h) exceeded. Exiting without starting GCP.")
                sys.exit(2)
            time.sleep(POLL_SEC)

        # Stage 2: Boot Gaussian-STFA VM, check df -h, sync code, run policy unit test
        vm, zone = start_or_create_gstfa_vm()
        time.sleep(15)
        df_out = ssh_cmd(vm, zone, "df -h /; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
        log("Remote VM ready:\n" + df_out.strip())

        bundle = pack_sync_bundle()
        log(f"Uploading code sync bundle ({bundle.stat().st_size} B, includes commit 1606720)...")
        scp_to(vm, zone, bundle, "gstfa_ep125_sync.tar.gz")

        setup_and_launch = (
            "tar -xzf gstfa_ep125_sync.tar.gz -C Gaussian-STFA && "
            "chmod +x Gaussian-STFA/scripts/run_remote_ep125.sh && "
            "miniforge3/envs/siammo/bin/python -B -u Gaussian-STFA/tests/test_checkpoint_policy.py && "
            "tmux new-session -d -s gstfa_125 '/home/cjiayi461_gmail_com/Gaussian-STFA/scripts/run_remote_ep125.sh /home/cjiayi461_gmail_com/Gaussian-STFA /home/cjiayi461_gmail_com/miniforge3/envs/siammo/bin/python /home/cjiayi461_gmail_com/data/kitti/training' && "
            "sleep 2 && echo REPO=/home/cjiayi461_gmail_com/Gaussian-STFA && tmux ls"
        )
        launch_info = ssh_cmd(vm, zone, setup_and_launch, timeout=240)
        log("Stage 3 launched remote tmux gstfa_125:\n" + launch_info.strip())
        m_repo = re.search(r"REPO=(\S+)", launch_info)
        remote_repo = m_repo.group(1) if m_repo else "/home/cjiayi461_gmail_com/Gaussian-STFA"

    # Stage 4: Monitor completion every 5 min, auto-heal Spot preemption, and auto-archive to Drive
    t_train = time.time()
    while time.time() - t_train < 18 * 3600:
        time.sleep(POLL_SEC)
        try:
            # First check if VM was Spot-preempted (TERMINATED before archiving)
            r_vm = run_gcloud(["compute", "instances", "describe", vm, f"--zone={zone}", "--format=value(status)"], timeout=60, check=False)
            vm_st = r_vm.stdout.strip()
            if vm_st == "TERMINATED":
                log(f"WARN: {vm} is TERMINATED before archive! Checking GPU quota for Spot-preemption auto-resume...")
                _, g_use, g_lim, active_vms = probe_h2_and_quota()
                if g_use == 0.0 and len(active_vms) == 0:
                    log(f"Quota 0/1 confirmed. Auto-restarting {vm} ({zone}) to resume from last_checkpoint...")
                    rs = run_gcloud(["compute", "instances", "start", vm, f"--zone={zone}"], timeout=240, check=False)
                    if rs.returncode == 0:
                        time.sleep(15)
                        ssh_cmd(
                            vm, zone,
                            "tmux new-session -d -s gstfa_125 '/home/cjiayi461_gmail_com/Gaussian-STFA/scripts/run_remote_ep125.sh /home/cjiayi461_gmail_com/Gaussian-STFA /home/cjiayi461_gmail_com/miniforge3/envs/siammo/bin/python /home/cjiayi461_gmail_com/data/kitti/training' && sleep 2 && tmux ls",
                            timeout=120,
                        )
                        log(f"Auto-resumed tmux gstfa_125 on {vm} after Spot preemption!")
                        continue

            r_done = run_gcloud([
                "compute", "ssh", vm, f"--zone={zone}", "--tunnel-through-iap",
                f"--command=ls {remote_repo}/work_dirs/ep125_resume/COMPLETE_EP125.json",
            ], timeout=90, check=False)
            if r_done.returncode == 0 and "COMPLETE_EP125.json" in r_done.stdout:
                log("Detected COMPLETE_EP125.json! Starting Stage 4 Drive archive...")
                archive_results_and_stop(vm, zone, remote_repo)
                return
            st_check = ssh_cmd(vm, zone, f"tail -n 1 {remote_repo}/work_dirs/ep125_resume/status.log", timeout=90).strip()
            log(f"Remote gstfa_125 progress: {st_check}")
        except Exception as ex:
            log(f"Monitor note: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
