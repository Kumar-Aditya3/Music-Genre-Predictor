"""Check TAR file structure"""
import tarfile
from pathlib import Path

tar_path = Path('d:/mtg_melspecs/data/raw_30s_melspecs-00.tar')
with tarfile.open(tar_path) as tar:
    members = tar.getmembers()
    print(f'Total members in TAR: {len(members)}')
    print(f'\nFirst 20 members:')
    for m in members[:20]:
        print(f'  {m.name} (isdir: {m.isdir()})')
