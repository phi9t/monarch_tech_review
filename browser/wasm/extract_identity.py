"""Compile the pinned Hyperactor identity types, parser and lexer for workers."""

import re
from hashlib import sha256
from pathlib import Path


def generate(root: Path) -> str:
    def read(name, digest):
        data = (root / "hyperactor/src" / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Review Hyperactor identity extraction for {name}")
        return data.decode()

    ids = read(
        "id.rs",
        "705f54cb1e1bdc71c64f6bc42e44d25d2cc902b318fc57eb496219d9fd07e26b",
    ).splitlines(keepends=True)
    ports = read(
        "port.rs",
        "324bc7ab8c1528ad115e6cbd52264f9420419c7fd52fef828316cb39889cf20a",
    ).splitlines(keepends=True)
    parser = read(
        "parse/id.rs",
        "11b70b5f80d422f7a932c8e3ef5dd5569c79e73f7a197183ff8f74bb04202479",
    ).splitlines(keepends=True)
    lexer = read(
        "parse/lex.rs",
        "9d0efd47b4ed4b831ff4d89560ef252ffeb7dea483c63845b3118f0b5f955c08",
    )
    errors = read(
        "parse/error.rs",
        "2fc0a0befda83f2a15ae4b9f1885247806076f023deb00e5cb7fd1bae22159d2",
    )

    # Keep explicit instance construction, identity comparisons and formatting.
    # Skip RNG constructors, socket paths, serde and legacy FromStr adapters.
    types = "".join(
        ids[:37]
        + ids[38:41]
        + ids[43:45]
        + ids[60:187]  # Label
        + ids[200:212]
        + ids[226:227]
        + ids[237:274]
        + ids[279:353]  # Uid
        + ids[476:492]
        + ids[499:506]
        + ids[513:523]
        + ids[542:585]  # ProcId
        + ids[595:621]
        + ids[637:712]  # ActorId
        + ids[720:808]  # PortId
    )
    # Browser labels use an ordinary owned string. The wire grammar is unchanged.
    types = types.replace("SmolStr::new(", "String::from(").replace("SmolStr", "String")
    # The parser handles ephemeral, handler and control ports directly. Skip
    # Named/TypeUri construction and the standalone Port::from_str adapter.
    port = "".join(
        ports[:11]
        + ports[12:14]
        + ports[19:75]
        + ports[86:92]
        + ports[97:156]
        + ports[173:198]
    )
    # The generic Id sum type and its single EnumAsInner test aren't needed.
    parse = "".join(
        parser[:15] + parser[16:38] + parser[45:70] + parser[95:362] + parser[369:]
    )
    code = (
        f"mod id {{\n{types}}}\n"
        f"mod port {{\n{port}}}\n"
        "mod parse {\n"
        f"pub mod lex {{\n{lexer}}}\n"
        f"pub mod error {{\n{errors}}}\n"
        f"pub mod id {{\n{parse}}}\n"
        "}\n"
    )
    # Nest the original modules under identity and drop native derive dependencies.
    code = code.replace("crate::", "crate::identity::")
    code = code.replace(", Serialize, Deserialize", "").replace(", EnumAsInner", "")
    code = code.replace(", thiserror::Error", "")
    return re.sub(
        r"^    (?:EnumAsInner,|Serialize,|Deserialize|#\[error\(.*\)\])\n",
        "",
        code,
        flags=re.MULTILINE,
    )
