"""Keep upstream sender ordering and the entire Tokio-backed receiver."""

from hashlib import sha256
from pathlib import Path


def generate(root: Path) -> dict[str, str]:
    def read(name, digest):
        src = (root / "hyperactor/src" / name).read_bytes()
        if sha256(src).hexdigest() != digest:
            raise ValueError(f"Review ordering extraction for {name}")
        return src.decode().splitlines(keepends=True)

    order = read(
        "ordering.rs",
        "6d4b0a24ed8d761da439566b6ca2108b6c1e0f70233724790581a5eeca540dff",
    )
    receive = read(
        "sequenced.rs",
        "73b3c7e4dec7ad2891969428a2ce16d82a503ded2dcb8ff639f20a2af648ed7c",
    )
    # Retain the port key derivation and single-send API, omitting external
    # serialization derives, the config-dependent batch API and native tests.
    sender = "".join(order[:7] + order[179:223] + order[260:322]) + "}\n"
    sender = sender.replace(
        "Debug, Serialize, Deserialize, Clone, Named, AttrValue, PartialEq",
        "Debug, Clone, PartialEq",
    )
    # Keep the receiver's async and try_recv paths, channel constructors,
    # reorder buffers and live snapshot logic. Addresses and session IDs
    # are supplied by our local adapter instead of native transports.
    snapshot = "".join(order[39:102]).replace(
        "Debug, Clone, Serialize, Deserialize, PartialEq, Named, AttrValue",
        "Debug, Clone, PartialEq",
    )
    receiver = (
        "".join(receive[:7] + receive[12:22])
        + snapshot
        + "}\n"
        + "".join(receive[29:534])
    )
    return {"sender": sender, "receiver": receiver}
