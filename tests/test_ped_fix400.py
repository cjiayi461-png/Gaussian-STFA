import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mmengine import Config

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from scripts.compare_ped_fix400 import compare, ARMS_FP


def test_ped_fix400():
    configs = root / 'configs/frontend_3dgs'
    for arm, _ in ARMS_FP:
        cfg = Config.fromfile(str(configs / 'ped_fix400' / f'kitti_ped_fix400_{arm}.py'),
                              import_custom_modules=False)
        old = Config.fromfile(str(configs / 'fullpower_aligned' / f'kitti_ped_fp400_{arm}.py'),
                              import_custom_modules=False)
        assert cfg.model.backbone == old.model.backbone and not cfg.model.cfg.box_aware
        assert cfg.model.head.fix_yaw_scale and cfg.category_name == 'Pedestrian'
        assert cfg.train_dataloader.batch_size == 128
        assert cfg.optim_wrapper.type == 'OptimWrapper' and cfg.optim_wrapper.accumulative_counts == 2
        assert cfg.optim_wrapper.optimizer == old.optim_wrapper.optimizer
        assert cfg.train_dataset == cfg.train_dataloader.dataset
        aug = cfg.train_dataset.cfg
        assert aug.flip and aug.time_flip and aug.official_siammo and aug.motion_aug
        assert not old.train_dataset.cfg.flip and not old.train_dataset.cfg.time_flip
        assert cfg.val_dataloader.dataset.dataset.split == 'Valid'
        assert cfg.test_dataloader.dataset.dataset.split == 'Test'
        for key in ('train_cfg', 'param_scheduler', 'milestone_epochs', 'converged_best',
                    'test_oracle_best', 'default_hooks'):
            assert cfg[key] == old[key]
    with TemporaryDirectory() as base:
        for folder, score in [('fullpower_aligned/fe3dgs_ped_fp400ep', 60),
                              ('ped_fix400/fe3dgs_ped_fix400ep', 62)]:
            ev = Path(base) / folder / 'eval_json'
            ev.mkdir(parents=True)
            for tag, value in [('best_ours_val', score), ('best_test_oracle', 70)]:
                data = dict(runs=dict(none=dict(closed_loop_all=dict(success=value, precision=90))))
                (ev / f'arm0_hard_mean_{tag}_test.json').write_text(json.dumps(data))
        with compare(base).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 14 and float(rows[0]['delta_S']) == 2
        assert rows[1]['delta_S'] == '' and float(rows[4]['delta_S']) == 0


if __name__ == '__main__':
    test_ped_fix400()
    print('Ped Fix400 checks passed')
