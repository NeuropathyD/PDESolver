"""Extend the short-rollout report with the first-chunk long objective."""
import argparse
import json
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from scripts import report_rssm_pde_v6_12 as previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    previous.main()
    path, = (args.run_root / 'train').glob('*/summary.json')
    saved = json.loads(path.read_text())
    config = saved['config']
    lines = ['', '## First-chunk autonomous objective', '',
             f"Mode: {config['long_rollout_mode']}; weight: {config['long_rollout_weight']}; "
             f"curriculum schedule (start epoch, blocks): {config['long_rollout_schedule']}.", '',
             f"Validation long branches always cover {config['long_validation_blocks']} blocks. Long losses below are minibatch-averaged "
             'physical relative L2; checkpoint selection uses the separately aggregated fixed-subset '
             'full relative L2. Curriculum training mixed losses across stages are not directly comparable.', '',
             f"| Epoch | Train blocks | Train long L2 | Val long L2 ({config['long_validation_blocks']} blocks) |",
             '|---:|---:|---:|---:|']
    for epoch, (tr, va) in enumerate(zip(saved['history']['train'], saved['history']['val']), 1):
        lines.append(f"| {epoch} | {tr['long_rollout_blocks']:.0f} | {tr['long_rollout']:.9g} | {va['long_rollout']:.9g} |")
    report = args.run_root / 'report' / 'summary.md'
    report.write_text(report.read_text() + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
