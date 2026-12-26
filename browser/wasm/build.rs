use std::{env, process::Command};

fn main() {
    for path in [
        "compile_core.py",
        "extract_mail.py",
        "extract_mesh.py",
        "extract_routing.py",
        "extract_wire.py",
        "extract_duplex.py",
        "extract_identity.py",
        "extract_health.py",
        "../../third_party/monarch/hyperactor_mesh/src/mesh_controller.rs",
        "../../third_party/monarch/hyperactor_mesh/src/resource.rs",
        "../../third_party/monarch/hyperactor/src/id.rs",
        "../../third_party/monarch/hyperactor/src/port.rs",
        "../../third_party/monarch/hyperactor/src/parse/id.rs",
        "../../third_party/monarch/hyperactor/src/parse/lex.rs",
        "../../third_party/monarch/hyperactor/src/parse/error.rs",
        "../../third_party/monarch/hyperactor/src/sequenced.rs",
        "../../third_party/monarch/hyperactor/src/ordering.rs",
        "../../third_party/monarch/hyperactor/src/channel/net.rs",
        "../../third_party/monarch/hyperactor/src/channel/net/framed.rs",
        "../../third_party/monarch/hyperactor/src/channel/net/session.rs",
        "../../third_party/monarch/hyperactor_cast/src/tile.rs",
        "../../third_party/monarch/ndslice/src/view.rs",
        "../../third_party/monarch/ndslice/src/slice.rs",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=MONARCH_PYTHON");
    let python = env::var_os("MONARCH_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(python)
        .current_dir("..")
        .args(["-m", "wasm.compile_core", "--emit"])
        .arg(env::var_os("OUT_DIR").unwrap())
        .status()
        .expect("Python is required to extract pinned Monarch Rust sources");
    assert!(status.success(), "Monarch extraction failed");
}
