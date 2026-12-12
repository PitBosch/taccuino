"""Packaging hook: ship the native library sources (`native/`) inside the wheel as `taccuino/native_src/`.

`taccuino.native` hashes them to find the matching prebuilt library release and applies the patch when building;
without this a non-editable install (uv tool, pip install <url>) would not find them. Editable installs keep
reading `native/` from the checkout."""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        dst = Path(self.build_lib) / "taccuino" / "native_src"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("whisper.cpp.commit", "whisper.cpp-taccuino.patch"):
            shutil.copyfile(Path(__file__).resolve().parent / "native" / name, dst / name)


setup(cmdclass={"build_py": BuildPy})
