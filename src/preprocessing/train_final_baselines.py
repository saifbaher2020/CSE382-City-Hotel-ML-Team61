"""Run optimized supervised baselines; preserve unchanged clustering reference."""
from pathlib import Path
import argparse
import subprocess
import sys
import shutil


def main(original=False):
    src = Path(__file__).resolve().parents[1]
    for task in ('regression', 'classification'):
        cmd=[sys.executable, str(src/task/f'{task}_baseline.py')]
        if original:
            cmd.append('--original')
        subprocess.run(cmd, check=True)
    if original:
        subprocess.run([sys.executable, str(src/'clustering'/'clustering_baseline.py')], check=True)
    else:
        source=src.parent/'outputs'/'baselines_final'/'clustering'
        dest=src.parent/'outputs'/'baselines_optimized'/'clustering'
        if not (source/'metrics.csv').is_file():
            raise FileNotFoundError('Original clustering baseline is required')
        shutil.copytree(source,dest,dirs_exist_ok=True)
        print('Clustering unchanged: copied existing reference artifacts (not retrained).',flush=True)
    print('All baseline outputs ready; no final test evaluation.')

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',action='store_true',help='Explicitly rerun original baselines (overwrites original output files).')
    main(parser.parse_args().original)
