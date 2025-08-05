from marc.constants import LIB_DIRS
import os
import sys
from pathlib import Path

def setup_paths():
    for libdir in LIB_DIRS:
        sys.path.append(os.path.abspath(libdir))

def make_subdir(base_dir: Path, new_dir: str):
    directory = base_dir / Path(new_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory

setup_paths()