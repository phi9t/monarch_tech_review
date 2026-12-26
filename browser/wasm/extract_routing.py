"""Extract the cast geometry from the pinned Monarch checkout for rustc."""

from hashlib import sha256
from pathlib import Path

SOURCE = "hyperactor_cast/src/tile.rs"
# The ranges below are for the v0.8.1 gitlink. Fail closed on an upstream edit.
SHA256 = "65c361b82fb8e5d021bebe62587a871222892423281cfffbd9053883915576a9"


def generate(root: Path) -> str:
    """Keep the tilers and dispatch verbatim. The bridge supplies a dense Slice."""
    source = (root / SOURCE).read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != SHA256:
        raise ValueError(f"Review cast geometry extraction after changes to {SOURCE}")
    lines = source.splitlines(keepends=True)

    def span(first: int, last: int) -> str:
        return "".join(lines[first - 1 : last])

    # Exclude serialization, wire registration, ValueMesh payloads, Region
    # constructors and terminal-only traversal. The notebook visits every edge.
    return "".join(
        (
            span(1, 7),
            span(67, 67),
            "#[derive(Debug, Clone, PartialEq)]\n",
            span(102, 102),  # Tile
            span(105, 105),  # impl Tile
            span(113, 120),  # from_space, space
            span(132, 136),  # root_rank
            span(291, 677),  # Tiling and all three implementations
            "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n",
            span(685, 695),  # TilingPolicy
            span(738, 787),  # policy dispatch and structural node types
        )
    )
