import os
import os.path as osp
import sys
import tempfile
from unittest.mock import patch

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import watch_up


@patch('watch_up.subprocess.run', return_value=watch_up.subprocess.CompletedProcess([], 0))
def test_watch_up_hierarchy_state_dedup_and_exclusions(mock_upload):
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
        watch_up.run_single_scan(repo_root=tmp, uploader_bin=sys.executable, state_path=state_file,
                                 extra_roots=[tmp], stability_sec=0, dry_run=True)
        assert not osp.exists(state_file) and not mock_upload.called
        res1 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=False,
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
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=False,
        )
        assert res2['uploaded'] == 0, f'Unchanged files should be skipped: {res2}'

        # 3. Append new line to scalars.json -> only that 1 modified file re-uploads
        with open(logf, 'a', encoding='utf-8') as f:
            f.write('{"epoch": 45, "loss": 1.10}\n')
        res3 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=False,
        )
        assert res3['uploaded'] == 1, f'Modified log file should trigger 1 re-upload: {res3}'
    print('[PASS] watch_up hierarchy, 10s stability flow, deduplication & exclusions verified')


@patch('watch_up.subprocess.run', return_value=watch_up.subprocess.CompletedProcess([], 0))
def test_defer_best_checkpoint_until_training_finished(mock_upload):
    with tempfile.TemporaryDirectory() as tmp:
        out_root = osp.join(tmp, 'Gaussian-STFA-FE')
        arm1_dir = osp.join(out_root, 'frontend_3dgs_car_100ep', 'arm1_ctrl_a_geom')
        arm2_dir = osp.join(out_root, 'frontend_3dgs_ped_100ep', 'arm3_method_b_3dgs')
        os.makedirs(arm1_dir)
        os.makedirs(arm2_dir)

        best5 = osp.join(arm1_dir, 'best_precision_epoch_5.pth')
        best15 = osp.join(arm1_dir, 'best_precision_epoch_15.pth')
        ms40 = osp.join(arm1_dir, 'milestone_epoch_40.pth')
        for p, payload in ((best5, b'b5'), (best15, b'b15'), (ms40, b'm40')):
            with open(p, 'wb') as f:
                f.write(payload)

        state_file = osp.join(tmp, 'ms_cache', 'state.json')

        # 1. Before epoch_100.pth / .eval_done: milestone_epoch_40 uploads, both best_*.pth are skipped
        res1 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=False,
        )
        assert res1['uploaded'] == 1, f'Expected only milestone_epoch_40 uploaded, got {res1}'
        st1 = watch_up.load_state(state_file)
        assert 'Gaussian-STFA-FE/frontend_3dgs_car_100ep/arm1_ctrl_a_geom/milestone_epoch_40.pth' in st1
        assert all('best_precision_epoch_' not in k for k in st1), f'best_*.pth leaked early: {list(st1.keys())}'

        # 2. Simulate best_5 pruned by CheckpointHook, training finishes with epoch_100.pth
        os.remove(best5)
        ep100 = osp.join(arm1_dir, 'epoch_100.pth')
        with open(ep100, 'wb') as f:
            f.write(b'ep100')

        res2 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[out_root],
            stability_sec=0.05,
            dry_run=False,
        )
        assert res2['uploaded'] == 2, f'Expected epoch_100 + final best_15 uploaded, got {res2}'
        st2 = watch_up.load_state(state_file)
        assert 'Gaussian-STFA-FE/frontend_3dgs_car_100ep/arm1_ctrl_a_geom/best_precision_epoch_15.pth' in st2
        assert 'Gaussian-STFA-FE/frontend_3dgs_car_100ep/arm1_ctrl_a_geom/epoch_100.pth' in st2
        assert 'Gaussian-STFA-FE/frontend_3dgs_car_100ep/arm1_ctrl_a_geom/best_precision_epoch_5.pth' not in st2

        # 3. Verify .eval_done also unlocks best_*.pth (and custom path:prefix extra-root)
        best75 = osp.join(arm2_dir, 'best_precision_epoch_75.pth')
        with open(best75, 'wb') as f:
            f.write(b'b75')
        with open(osp.join(arm2_dir, '.eval_done'), 'w', encoding='utf-8') as f:
            f.write('2026-12-29 00:00:00\n')

        res3 = watch_up.run_single_scan(
            repo_root=tmp,
            uploader_bin=sys.executable,
            state_path=state_file,
            extra_roots=[f'{out_root}:CustomFE'],
            stability_sec=0.05,
            dry_run=False,
        )
        st3 = watch_up.load_state(state_file)
        assert 'CustomFE/frontend_3dgs_ped_100ep/arm3_method_b_3dgs/best_precision_epoch_75.pth' in st3
        assert res3['uploaded'] >= 1
    print('[PASS] defer best_*.pth until epoch_100/.eval_done & Gaussian-STFA-FE / path:prefix routing verified')


if __name__ == '__main__':
    test_watch_up_hierarchy_state_dedup_and_exclusions()
    test_defer_best_checkpoint_until_training_finished()
