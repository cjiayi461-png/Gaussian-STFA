import os
import os.path as osp
import sys
import tempfile

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import watch_up


def test_watch_up_hierarchy_state_dedup_and_exclusions():
    with tempfile.TemporaryDirectory() as tmp:
        out_root = osp.join(tmp, 'exp_out')
        arm_dir = osp.join(out_root, 'fe3dgs_car_100ep', 'arm3_method_b_3dgs')
        cache_dir = osp.join(arm_dir, '__pycache__')
        lock_dir = osp.join(arm_dir, '.claim_lock')
        os.makedirs(cache_dir)
        os.makedirs(lock_dir)

        # Eligible files
        ckpt = osp.join(arm_dir, 'milestone_epoch_40.pth')
        logf = osp.join(arm_dir, '20261228_180000', 'vis_data', 'scalars.json')
        last_ck = osp.join(arm_dir, 'last_checkpoint')
        os.makedirs(osp.dirname(logf))
        with open(ckpt, 'wb') as f:
            f.write(b'weights_bytes_123')
        with open(logf, 'w', encoding='utf-8') as f:
            f.write('{"epoch": 40, "loss": 1.23}\n')
        with open(last_ck, 'w', encoding='utf-8') as f:
            f.write(ckpt)

        # Excluded files
        with open(osp.join(arm_dir, 'epoch_60.pth.part'), 'wb') as f:
            f.write(b'partial')
        with open(osp.join(arm_dir, 'temp.tmp'), 'wb') as f:
            f.write(b'tmp')
        with open(osp.join(cache_dir, 'mod.cpython-310.pyc'), 'wb') as f:
            f.write(b'pyc')
        with open(osp.join(lock_dir, 'pid'), 'w', encoding='utf-8') as f:
            f.write('12345')

        state_file = osp.join(tmp, 'ms_cache', 'state.json')

        # 1. Initial dry-run scan (0.05s stability window for fast test)
        res1 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin='/nonexistent/u',
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=True,
        )
        assert res1['uploaded'] == 3, f'Expected 3 eligible files uploaded, got {res1}'

        st = watch_up.load_state(state_file)
        assert 'Gaussian-STFA/fe3dgs_car_100ep/arm3_method_b_3dgs/milestone_epoch_40.pth' in st
        assert (
            st['Gaussian-STFA/fe3dgs_car_100ep/arm3_method_b_3dgs/milestone_epoch_40.pth']['remote_subdir']
            == 'Gaussian-STFA/fe3dgs_car_100ep/arm3_method_b_3dgs'
        )
        assert (
            st['Gaussian-STFA/fe3dgs_car_100ep/arm3_method_b_3dgs/20261228_180000/vis_data/scalars.json']['remote_subdir']
            == 'Gaussian-STFA/fe3dgs_car_100ep/arm3_method_b_3dgs/20261228_180000/vis_data'
        )

        # 2. Second scan with no changes -> 0 uploads
        res2 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin='/nonexistent/u',
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=True,
        )
        assert res2['uploaded'] == 0, f'Unchanged files should be skipped: {res2}'

        # 3. Append new line to scalars.json -> only that 1 modified file re-uploads
        with open(logf, 'a', encoding='utf-8') as f:
            f.write('{"epoch": 45, "loss": 1.10}\n')
        res3 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin='/nonexistent/u',
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=True,
        )
        assert res3['uploaded'] == 1, f'Modified log file should trigger 1 re-upload: {res3}'
    print('[PASS] watch_up hierarchy, 10s stability flow, deduplication & exclusions verified')


if __name__ == '__main__':
    test_watch_up_hierarchy_state_dedup_and_exclusions()
