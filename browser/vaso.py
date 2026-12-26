"""Select Vaso's Wasm64 packages for the notebook workers."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

PINS = Path(__file__).with_name("vaso.json")
OUTPUTS = {
    "pytorch": "pytorch/emscripten-wasm64",
    "libtorch": "pytorch/emscripten-wasm64",
    "jax": "jax/noarch",
    "jaxlib": "jax/emscripten-wasm64",
}


def manifest(built: Path | None = None, destination: Path | None = None) -> dict:
    """Use all four local outputs together. Omit destination to check without writing."""
    pins = json.loads(PINS.read_text())
    if built is None:
        return {**pins, "source": "published"}

    entries = {
        Path(item["url"]).name.rsplit("-", 2)[0]: item
        for item in pins["torch"] + pins["jax"]
    }
    archives = {}
    for name, directory in OUTPUTS.items():
        folder = built / directory
        files = list(folder.glob(f"{name}-*.tar.bz2"))
        if len(files) != 1 or not files[0].is_file():
            raise ValueError(f"Expected one {name} archive in {folder}")
        archives[name] = files[0]

    if destination is not None:
        (destination / "vaso").mkdir(parents=True, exist_ok=True)
    for name, path in archives.items():
        url = f"vaso/{path.name}"
        if destination is not None:
            path = shutil.copyfile(path, destination / url)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries[name].update(url=url, sha256=digest)
    return {**pins, "source": "local"}


def verify_lock(lock: Path) -> None:
    """Match every pinned URL and digest against Vaso's Pixi v7 package records."""
    packages = dict(
        re.findall(
            r"^- conda: (\S+)\n  sha256: ([0-9a-f]{64})$",
            lock.read_text(),
            re.MULTILINE,
        )
    )
    pins = manifest()
    for family in ("common", "torch", "jax"):
        for item in pins[family]:
            if packages.get(item["url"]) != item["sha256"]:
                raise ValueError(f"Missing or mismatched Vaso pin for {item['url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock", type=Path, required=True, help="Vaso's Wasm64 pixi.lock"
    )
    args = parser.parse_args()
    try:
        verify_lock(args.lock)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {PINS.name} against {args.lock}")
