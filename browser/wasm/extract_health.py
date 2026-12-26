"""Extract Hyperactor's resource status and rank health rules from the gitlink."""

from hashlib import sha256
from pathlib import Path


def generate(root: Path) -> str:
    def read(name: str, digest: str) -> list[str]:
        source = (root / "hyperactor_mesh/src" / name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f"Review worker health extraction for {name}")
        return source.decode().splitlines(keepends=True)

    resource = read(
        "resource.rs",
        "0b85b94e2295e3559047fd053cbd659cd08118e30f43bdfbbffcd05e44a2d582",
    )
    controller = read(
        "mesh_controller.rs",
        "ec4800c6970f64ef9d766a62480d794e4ed66cfaa2135e03ce1a473451a4d57f",
    )
    # Status and all its predicates. Drop only the external derives and
    # strum's display attributes. The browser sends scalar tags over the ABI.
    status = (
        resource[49:50]
        + resource[76:80]
        + resource[83:88]
        + resource[90:103]
        + resource[104:106]
        + resource[107:155]
    )
    # The browser owns worker error details and notification delivery.
    # Keep the rank map, maybe_update and both termination checks verbatim.
    return "".join(
        resource[:7]
        + ["mod resource {\n"]
        + status
        + ["}\n"]
        + controller[8:9]
        + ["#[derive(Default)]\n"]
        + controller[98:104]
        + controller[116:119]
        + controller[135:168]
        + ["}\n"]
    )
