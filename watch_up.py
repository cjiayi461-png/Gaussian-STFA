#!/usr/bin/env python3
"""Asynchronous ModelScope uploader daemon (`watch_up.py`).

Scans experiment output & log directories every 600s (10 min), verifies 10-second file-size
stability before uploading via `/2TB/cjy/u <local_file> <remote_subdir>`, tracks `(size, mtime_ns)`
state in `/2TB/cjy/ms_cache/gaussian_stfa_upload_state.json`, preserves full directory hierarchy
under `<repo_name>/<relative_parent>`, and never blocks or crashes training.
"""
import argparse
import datetime as dt
import json
import os
import os.path as osp
import subprocess
import sys
import time


REPO_NAME = 'Gaussian-STFA'
ALLOWED_EXTS = {
    '.pth', '.ckpt', '.pt',
    '.py', '.log', '.json', '.csv', '.txt',
    '.yaml', '.yml', '.md', '.png', '.pdf', '.sh',
}
ALLOWED_EXACT_NAMES = {'last_checkpoint'}
EXCLUDED_DIRS = {'__pycache__', '.git', '.claim_lock', '.gpu_claim', 'tmp', 'cache'}
EXCLUDED_SUFFIXES = ('.tmp', '.part', '.lock', '.swp', '.pyc', '.pyo', '~')


def _now_str() -> str:
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _log(msg: str, log_fp=None):
    line = f'[{_now_str()}] [watch_up] {msg}'
    print(line, flush=True)
    if log_fp is not None:
        try:
            log_fp.write(line + '\n')
            log_fp.flush()
        except OSError:
            pass


def load_state(state_path: str) -> dict:
    if not osp.isfile(state_path):
        return {}
    try:
        with open(state_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(state_path: str, state: dict):
    os.makedirs(osp.dirname(osp.abspath(state_path)), exist_ok=True)
    tmp_path = state_path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp_path, state_path)


def is_eligible_file(fpath: str, fname: str) -> bool:
    if fname.startswith('.') and fname not in ALLOWED_EXACT_NAMES:
        return False
    if fname.endswith(EXCLUDED_SUFFIXES):
        return False
    if osp.islink(fpath):
        return False
    if fname in ALLOWED_EXACT_NAMES:
        return True
    _, ext = osp.splitext(fname)
    return ext.lower() in ALLOWED_EXTS


BEST_CKPT_EXTS = {'.pth', '.ckpt', '.pt'}
TRAIN_DONE_MARKERS = ('epoch_100.pth', 'epoch_200.pth', 'epoch_400.pth', '.eval_done')


def is_best_checkpoint(fname: str) -> bool:
    if not fname.startswith('best_'):
        return False
    _, ext = osp.splitext(fname)
    return ext.lower() in BEST_CKPT_EXTS


def is_training_finished(dirpath: str) -> bool:
    return any(osp.isfile(osp.join(dirpath, marker)) for marker in TRAIN_DONE_MARKERS)


def _parse_extra_root(spec: str):
    """Parse `--extra-root` accepting `path:prefix` or plain `path` (safe on Windows drive letters)."""
    # Only treat ':' as prefix separator if it is not a Windows drive letter (index 1) and full string isn't an existing dir
    sep_idx = spec.rfind(':')
    if sep_idx > 1 and not osp.isdir(spec):
        path_part = spec[:sep_idx]
        prefix_part = spec[sep_idx + 1 :].strip().strip('/')
        if prefix_part:
            return path_part, prefix_part

    parts = [p for p in spec.replace('\\', '/').split('/') if p]
    if 'Gaussian-STFA-FE' in parts:
        return spec, 'Gaussian-STFA-FE'
    if 'Gaussian-STFA' in parts:
        return spec, 'Gaussian-STFA'
    return spec, REPO_NAME


def discover_scan_roots(repo_root: str, extra_roots):
    """Return list of `(abs_root_dir, remote_prefix)` pairs deduplicated by realpath."""
    repo_base = osp.basename(osp.realpath(repo_root)) if repo_root else REPO_NAME
    local_prefix = repo_base if repo_base.startswith('Gaussian-STFA') else REPO_NAME

    candidates = [
        ('/2TB/cjy/work_dirs/Gaussian-STFA', REPO_NAME),
        ('/2TB/cjy/work_dirs/Gaussian-STFA-FE', 'Gaussian-STFA-FE'),
        ('/2TB/cjy/logs/Gaussian-STFA', f'{REPO_NAME}/logs'),
        ('/2TB/cjy/Gaussian-STFA/work_dirs', REPO_NAME),
        ('/2TB/cjy/Gaussian-STFA-FE/work_dirs', 'Gaussian-STFA-FE'),
        (osp.join(repo_root, 'work_dirs'), local_prefix),
        (osp.join(repo_root, 'outputs'), f'{local_prefix}/outputs'),
    ]
    for r in extra_roots or []:
        if r:
            candidates.append(_parse_extra_root(r))

    seen_real = set()
    roots = []
    for path_str, prefix in candidates:
        if not path_str or not osp.isdir(path_str):
            continue
        if osp.islink(path_str):
            continue
        rp = osp.realpath(path_str)
        if rp in seen_real:
            continue
        seen_real.add(rp)
        roots.append((rp, prefix))
    return roots


def collect_changed_candidates(roots, state: dict):
    """Find all eligible regular files whose (size, mtime_ns) differs from uploaded state."""
    candidates = []
    for root_dir, remote_prefix in roots:
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
            # Prune excluded directories & any directory symlinks in-place
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in EXCLUDED_DIRS
                and not d.startswith('.claim')
                and not osp.islink(osp.join(dirpath, d))
            ]
            for fname in sorted(filenames):
                fpath = osp.join(dirpath, fname)
                if not is_eligible_file(fpath, fname):
                    continue
                # Defer best_*.{pth,ckpt,pt} upload until training finishes in this directory
                if is_best_checkpoint(fname) and not is_training_finished(dirpath):
                    continue
                try:
                    st = os.stat(fpath, follow_symlinks=False)
                except OSError:
                    continue
                if st.st_size == 0 and fname != 'last_checkpoint':
                    continue

                rel_from_root = osp.relpath(fpath, root_dir).replace('\\', '/')
                state_key = f'{remote_prefix}/{rel_from_root}'
                prev = state.get(state_key)
                if (
                    prev is not None
                    and prev.get('size') == st.st_size
                    and prev.get('mtime_ns') == st.st_mtime_ns
                ):
                    continue

                rel_parent = osp.dirname(rel_from_root).replace('\\', '/')
                if rel_parent in ('', '.'):
                    remote_subdir = remote_prefix
                else:
                    remote_subdir = f'{remote_prefix}/{rel_parent}'

                candidates.append(
                    {
                        'fpath': fpath,
                        'state_key': state_key,
                        'remote_subdir': remote_subdir,
                        'size_t0': st.st_size,
                        'mtime_t0': st.st_mtime_ns,
                    }
                )
    return candidates


def run_single_scan(
    repo_root: str,
    uploader_bin: str,
    state_path: str,
    extra_roots=None,
    stability_sec: float = 10.0,
    upload_timeout_sec: int = 900,
    dry_run: bool = False,
):
    state = load_state(state_path)
    roots = discover_scan_roots(repo_root, extra_roots)
    if not roots:
        _log('No existing output directories to scan yet.')
        return {'uploaded': 0, 'failed': 0, 'skipped_unstable': 0}

    candidates = collect_changed_candidates(roots, state)
    if not candidates:
        _log(f'Scan clean: 0 changed files across {len(roots)} root(s).')
        return {'uploaded': 0, 'failed': 0, 'skipped_unstable': 0}

    _log(
        f'Detected {len(candidates)} new/updated file(s); waiting {stability_sec:.0f}s to verify write completion...'
    )
    time.sleep(stability_sec)

    uploaded = 0
    failed = 0
    skipped_unstable = 0

    for item in candidates:
        fpath = item['fpath']
        try:
            st1 = os.stat(fpath, follow_symlinks=False)
        except OSError:
            skipped_unstable += 1
            continue

        # Size must be 100% unchanged across the >=10s window right before upload
        if st1.st_size != item['size_t0']:
            # If previous uploads took a while and this file (e.g. .log) grew, test a dedicated 10s window
            s_a = st1.st_size
            time.sleep(stability_sec)
            try:
                st1 = os.stat(fpath, follow_symlinks=False)
            except OSError:
                skipped_unstable += 1
                continue
            if st1.st_size != s_a:
                _log(f'SKIP (actively growing): {fpath} ({s_a} -> {st1.st_size} bytes)')
                skipped_unstable += 1
                continue

        remote_subdir = item['remote_subdir']
        if dry_run:
            _log(f'[DRY-RUN] {fpath} ({st1.st_size} B) -> {remote_subdir}')
            state[item['state_key']] = {
                'size': st1.st_size,
                'mtime_ns': st1.st_mtime_ns,
                'remote_subdir': remote_subdir,
                'uploaded_at': _now_str(),
            }
            save_state(state_path, state)
            uploaded += 1
            continue

        if not osp.isfile(uploader_bin):
            _log(f'ERROR: uploader binary not found at {uploader_bin}')
            failed += 1
            break

        try:
            proc = subprocess.run(
                [uploader_bin, fpath, remote_subdir],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=upload_timeout_sec,
                check=False,
            )
            if proc.returncode == 0:
                state[item['state_key']] = {
                    'size': st1.st_size,
                    'mtime_ns': st1.st_mtime_ns,
                    'remote_subdir': remote_subdir,
                    'uploaded_at': _now_str(),
                }
                save_state(state_path, state)
                uploaded += 1
                _log(f'OK: {fpath} ({st1.st_size} B) -> {remote_subdir}')
            else:
                failed += 1
                tail_out = (proc.stdout or '').strip()[-400:]
                _log(f'FAIL (rc={proc.returncode}): {fpath} -> {remote_subdir} | {tail_out}')
        except Exception as exc:
            failed += 1
            _log(f'EXCEPTION uploading {fpath} -> {remote_subdir}: {exc!r}')

    _log(f'Cycle summary: uploaded={uploaded}, failed={failed}, skipped_unstable={skipped_unstable}')
    return {'uploaded': uploaded, 'failed': failed, 'skipped_unstable': skipped_unstable}


def main():
    ap = argparse.ArgumentParser(description='Background ModelScope Experiment Sync Daemon')
    ap.add_argument('--repo-root', default=osp.dirname(osp.abspath(__file__)))
    ap.add_argument('--uploader', default='/2TB/cjy/u')
    ap.add_argument('--state-file', default='/2TB/cjy/ms_cache/gaussian_stfa_upload_state.json')
    ap.add_argument('--interval', type=int, default=600, help='Scan interval in seconds (default: 600)')
    ap.add_argument('--stability-sec', type=float, default=10.0, help='Write stability window (default: 10s)')
    ap.add_argument('--extra-root', action='append', default=[])
    ap.add_argument('--once', action='store_true', help='Run one scan cycle and exit')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    _log(
        f'Started daemon (PID={os.getpid()}) | interval={args.interval}s | '
        f'stability={args.stability_sec}s | state={args.state_file}'
    )

    while True:
        try:
            run_single_scan(
                repo_root=args.repo_root,
                uploader_bin=args.uploader,
                state_path=args.state_file,
                extra_roots=args.extra_root,
                stability_sec=args.stability_sec,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            _log(f'UNHANDLED CYCLE ERROR (continuing next cycle): {exc!r}')

        if args.once:
            break
        time.sleep(max(10, args.interval))


if __name__ == '__main__':
    main()
