"""Build only from the pinned NumPy installation and the upstream Python image."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import numpy


def main():
    if sys.version_info[:2] != (3, 12) or numpy.__version__ != "2.2.6":
        raise SystemExit("Use the locked replay environment")
    os.umask(0o077)
    site = Path(numpy.__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as temp:
        context = Path(temp)
        shutil.copyfile(Path(__file__).with_name("Dockerfile"), context / "Dockerfile")
        for name in ("numpy", "numpy.libs"):
            src = site / name
            if src.is_symlink() or any(p.is_symlink() for p in src.rglob("*")):
                raise SystemExit("Use the locked Linux x86_64 wheels")
            shutil.copytree(
                src, context / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        image = subprocess.check_output(
            ["docker", "build", "--network=none", "--quiet", "."], cwd=context, text=True
        ).strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise SystemExit("Expected one Docker image ID")
        print(image)


if __name__ == "__main__":
    main()
