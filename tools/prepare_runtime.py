"""Merge the audited source overlay with explicitly supplied upstream modules."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def prepare(upstream,output):
    upstream=Path(upstream).resolve();output=Path(output).resolve()
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    modules=manifest['external_base_dependency']['required_modules']
    for item in modules:
        source=upstream/item['upstream_path']
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Missing or different pinned upstream file: '+item['upstream_path'])
    if output.exists():
        raise FileExistsError('Runtime destination already exists; choose a new --output: '+str(output))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mge_runtime_',dir=output.parent) as folder:
        stage=Path(folder)/'runtime';(stage/'core').mkdir(parents=True)
        for item in modules:
            destination=stage/'core'/item['upstream_path'];destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(upstream/item['upstream_path'],destination)
        shutil.copytree(ROOT/'core',stage/'core',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (stage/'tools').mkdir();shutil.copy2(ROOT/'tools/frame_checkpoint.py',stage/'tools/frame_checkpoint.py')
        # Resolve project packages deterministically even if similarly named packages are installed.
        for name in ['datasets','utils']:
            (stage/'core'/name/'__init__.py').touch(exist_ok=True)
        (stage/'RUNTIME_MANIFEST.json').write_text(json.dumps(dict(upstream_commit=manifest['external_base_dependency']['commit'],
            upstream_modules=modules,core_manifest_sha256=hashlib.sha256((ROOT/'SOURCE_MANIFEST.json').read_bytes()).hexdigest()),indent=2)+'\n')
        stage.rename(output)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True,help='Local checkout of the pinned EndoGSLAM source')
    parser.add_argument('--output',type=Path,default=ROOT/'.runtime')
    args=parser.parse_args();print(prepare(args.upstream,args.output))


if __name__=='__main__':main()
