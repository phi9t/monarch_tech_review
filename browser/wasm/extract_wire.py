"""Extract synchronous parts of the v0.8.1 network path, retaining exact Rust source lines."""

from hashlib import sha256
from pathlib import Path


def generate(root: Path) -> str:
    """Build generated_wire.rs from the Monarch checkout. No Cargo dependencies or downloads."""
    channel = root / "hyperactor/src/channel"

    def source(name: str, digest: str) -> list[str]:
        path = channel / name
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(
                f"{path} differs from Monarch v0.8.1. Review wire extraction ranges."
            )
        return data.decode().splitlines(keepends=True)

    net = source(
        "net.rs", "d38b029b4e46a520aa127fceea0ab850cc795796fadfe41acb805591910133ce"
    )
    framed = source(
        "net/framed.rs",
        "3dee0579c1a5c70eb590e212bce5fcea016a97947b365ac06f51a73afc8a6167",
    )
    session = source(
        "net/session.rs",
        "bb4d620b10829eb9dd30331bef94a129477df8146a8115fd862650b3d88958d6",
    )

    def lines(src: list[str], start: int, end: int) -> str:
        return "".join(src[start - 1 : end])

    # The ABI provides an already decoded sequence number and a unit payload.
    # Leave out only tracing (862, 870) and the async queue send (876-879)
    # within the two success arms of recv_connected.
    return "".join(
        [
            lines(net, 1, 7),
            "// Generated from hyperactor/src/channel by extract_wire.py.\n",
            lines(net, 91, 91),  # SessionId without serialization derives
            lines(net, 118, 125),  # ProtocolKind and magic bytes
            lines(net, 135, 135),  # LINK_INIT_SIZE
            (
                "fn link_header(kind: ProtocolKind, session_id: SessionId, stream_id: u8)"
                " -> [u8; LINK_INIT_SIZE] {\n"
            ),
            lines(net, 152, 159),  # write_link_init before the stream write
            "    buf\n}\n",
            "fn frame_header(tag: u8, len: u64) -> [u8; 8] {\n",
            lines(framed, 215, 219),  # FrameWrite::new after length validation
            "    len_buf\n}\n",
            "fn receive(expected: u64, seq: u64) -> Result<u64, RecvLoopError> {\n",
            "    let mut next = Next {seq: expected};\n",
            "    match Ok::<_, ()>(Frame::Message(seq, ())) {\n",
            lines(session, 860, 861),
            lines(session, 863, 869),
            lines(session, 871, 875),
            "                        let () = msg;\n",
            lines(session, 880, 881),
            "        Err(()) => unreachable!(),\n    }\n    Ok(next.seq)\n}\n",
            "impl AckWatermark {\n",
            lines(session, 1090, 1113),  # complete record method
            "}\n",
        ]
    )
