"""Check the source-only release without importing PyTorch or requiring a GPU."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def main():
    files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x.startswith('.git') or x.startswith('.runtime') or x in {'__pycache__','external'} for x in p.relative_to(ROOT).parts)]
    blocked={'.npz','.npy','.pt','.pth','.ckpt','.ply','.png','.jpg','.jpeg','.tif','.tiff','.so','.zip','.mp4'}
    sensitive=re.compile(r'/root/|/home/|seetacloud|BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY|github_pat_[A-Za-z0-9_]+|ghp_[A-Za-z0-9]{20,}')
    for path in files:
        if path.suffix.lower() in blocked:raise ValueError('Non-source asset in release: '+str(path.relative_to(ROOT)))
        text=path.read_text()
        if path.name!='check_release.py' and sensitive.search(text):raise ValueError('Machine-specific path or sensitive pattern: '+str(path.relative_to(ROOT)))
        if path.suffix=='.py':ast.parse(text,filename=str(path))
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for item in manifest['files']:
        if hashlib.sha256((ROOT/item['staged_path']).read_bytes()).hexdigest()!=item['staged_sha256']:
            raise ValueError('Core differs from audited manifest: '+item['staged_path'])
    print(json.dumps(dict(status='PASS',files=len(files),python_files=sum(p.suffix=='.py' for p in files),
                          source_bytes=sum(p.stat().st_size for p in files),core_hashes_checked=len(manifest['files']))))


if __name__=='__main__':main()
