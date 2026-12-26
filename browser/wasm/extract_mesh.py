"""Extract the pinned ndslice geometry without linking the full runtime.

All production methods in slice.rs are retained. For view.rs we keep the
Extent and Point operations needed for logical rank conversion, omitting
the parser, rankspace, Region and other independent interfaces. Only derive
metadata is removed from the selected Rust items. No algorithm is rewritten.
"""

from hashlib import sha256
from pathlib import Path


def _source(root: Path, name: str, digest: str) -> list[str]:
    path = root / "ndslice" / "src" / name
    source = path.read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != digest:
        raise ValueError(f"Review the ndslice extraction before using a changed {path}")
    return source.splitlines(keepends=True)


def generate(root: Path) -> str:
    """Return Rust source for generated_mesh.rs. Ranges are 1-based inclusive."""
    layout = _source(
        root,
        "slice.rs",
        "9bda354faaf4863195a58ee8a6d2d6f274e4a7f462637a2eb2829776f3775e9d",
    )
    view = _source(
        root,
        "view.rs",
        "87dc42178bf26a61a8cb5c4a77a377ece9e7795a7c707bc62c020ae1d332a963",
    )

    # Include Meta's license notice and every production Slice item. The
    # std-only build doesn't serialize geometry or format thiserror messages.
    lines = layout[:10] + layout[12:942]
    lines.append("\n// ndslice/src/view.rs\nuse std::sync::Arc;\n")
    lines += view[68:123]  # 69–123: ExtentError, Extent, ExtentData
    lines += view[136:328]  # 137–328: Extent through to_slice
    lines.append("}\n")
    lines += view[498:643]  # 499–643: PointError, Point, CoordIter
    lines += view[706:756]  # 707–756: Point through coords
    lines.append("}\n")

    code = []
    for line in lines:
        if line.lstrip().startswith("#[error("):
            continue
        if line.startswith("#[derive("):
            line = (
                line.replace("Serialize, Deserialize, ", "")
                .replace("Deserialize, Serialize, ", "")
                .replace(", thiserror::Error", "")
                .replace(", Error", "")
            )
        code.append(line)
    return "".join(code)
