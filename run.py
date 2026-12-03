"""Launch a portable C3VD or SCARED configuration without changing algorithm settings."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['c3vd','scared'],required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--sequence',required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs')
    parser.add_argument('--runtime',type=Path,default=ROOT/'.runtime')
    parser.add_argument('--dataset-config',type=Path,help='Optional calibration/data YAML override')
    parser.add_argument('--show-config',action='store_true',help='Print resolved configuration; does not import CUDA code')
    args=parser.parse_args()
    os.environ.update(MGE_DATA_ROOT=str(args.data_root.resolve()),MGE_SEQUENCE=args.sequence,
                      MGE_OUTPUT_ROOT=str(args.output.resolve()))
    if args.dataset_config:os.environ['MGE_DATA_CONFIG']=str(args.dataset_config.resolve())
    config=ROOT/'configs'/(args.dataset+'.py')
    if args.show_config:
        print(json.dumps(runpy.run_path(str(config))['config'],indent=2));return
    main_file=args.runtime.resolve()/'core/scripts/main.py'
    if not main_file.is_file():
        parser.error('Prepare the runtime first with tools/prepare_runtime.py --upstream <checkout>')
    subprocess.run([sys.executable,str(main_file),str(config)],cwd=ROOT,check=True)


if __name__=='__main__':main()
