"""Compare like-for-like Pedestrian selections without replacing any four-class results."""
import argparse
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize_fullpower_aligned import (
    ARMS_FP, PROTOCOLS_FP, _resolve_fp_entry, _resolve_root_entry,
)


def compare(base, reference_base=None):
    root = Path(base) / 'ped_fix400' / 'fe3dgs_ped_fix400ep'
    path = root / 'Ped_Fix400_Comparison.csv'
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['protocol', 'arm', 'original_source', 'fix_source',
                         'original_S', 'original_P', 'fix_S', 'fix_P', 'delta_S', 'delta_P'])
        for proto, _ in PROTOCOLS_FP:
            for arm, _ in ARMS_FP:
                old = _resolve_fp_entry(reference_base or base, 'ped', arm, proto) or {}
                new = _resolve_root_entry(root, 400, 'ped', arm, proto) or {}
                metrics = ('success', 'precision')
                writer.writerow([proto, arm, old.get('source'), new.get('source'),
                                 *(d.get(k) for d in (old, new) for k in metrics),
                                 *(round(new[k] - old[k], 5) if old and new else None for k in metrics)])
    os.replace(tmp, path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-base', required=True)
    parser.add_argument('--reference-base')
    args = parser.parse_args()
    print(compare(args.work_base, args.reference_base))
