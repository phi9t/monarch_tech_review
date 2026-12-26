"""Extract Hyperactor's async framer and tagged channel multiplexer for a 32-bit target."""

from hashlib import sha256
from pathlib import Path


def generate(root: Path) -> str:
    path = root / "hyperactor/src/channel/net/framed.rs"
    data = path.read_bytes()
    if sha256(data).hexdigest() != (
        "3dee0579c1a5c70eb590e212bce5fcea016a97947b365ac06f51a73afc8a6167"
    ):
        raise ValueError(f"Review the async framer extraction after changes to {path}")

    lines = data.decode().splitlines(keepends=True)
    # Keep both state machines, excluding the write_frame helper and native tests.
    code = "".join(lines[:7] + lines[10:279]) + "}\n"
    code = code.replace("use futures::future::poll_fn;", "use std::future::poll_fn;")
    # The wire length is 56 bits, but Wasm's usize has only 32. Widen the
    # writer comparison and reject oversized lengths before reader allocation.
    code = code.replace("if len > (1 << 56) - 1", "if len as u64 > (1u64 << 56) - 1")
    code = code.replace(
        "let len = u64::from_be_bytes(*buf) as usize;",
        "let len = usize::try_from(u64::from_be_bytes(*buf))"
        ".map_err(|_| io::ErrorKind::InvalidData)?;",
    )

    path = root / "hyperactor/src/channel/net/session.rs"
    data = path.read_bytes()
    if sha256(data).hexdigest() != (
        "bb4d620b10829eb9dd30331bef94a129477df8146a8115fd862650b3d88958d6"
    ):
        raise ValueError(f"Review the tagged stream extraction after changes to {path}")

    # DemuxState through Mux. Stop before the native session dispatcher,
    # which depends on host clocks, network links and remote message types.
    lines = data.decode().splitlines(keepends=True)
    return code + "".join(lines[56:325])
