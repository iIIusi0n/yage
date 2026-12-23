//! Compiles every `tpc/*.c` with tpc-clang and generates `$OUT_DIR/elfs.rs`, which embeds each object as
//! `elfs::<NAME>` (the file stem in upper case). Without tpc-clang (a development machine without the SDK) the
//! objects are empty, so the crate still type-checks; the glue then refuses to instantiate those kernels.

use std::env;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const INCLUDE_DIR: &str = "/usr/lib/habanatools/include";

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compiler = env::var_os("TPC_CLANG").map(PathBuf::from).unwrap_or_else(|| "tpc-clang".into());
    println!("cargo:rerun-if-env-changed=TPC_CLANG");
    println!("cargo:rerun-if-changed=tpc");
    let available = Command::new(&compiler).arg("--version").output().is_ok_and(|o| o.status.success());
    if !available {
        println!("cargo:warning=tpc-clang not found: TPC kernels are empty stubs in this build");
    }

    let mut sources: Vec<PathBuf> = std::fs::read_dir("tpc")
        .expect("tpc/ directory")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "c"))
        .collect();
    sources.sort();
    let mut elfs = String::new();
    for source in &sources {
        let stem = source.file_stem().unwrap().to_str().unwrap();
        let object = out.join(format!("{stem}.o"));
        if available {
            compile(&compiler, source, &object);
        } else {
            std::fs::write(&object, []).unwrap();
        }
        let constant = stem.to_uppercase();
        writeln!(elfs, "pub const {constant}: &[u8] = include_bytes!({:?});", object.display().to_string()).unwrap();
    }
    std::fs::write(out.join("elfs.rs"), elfs).unwrap();
}

fn compile(compiler: &Path, source: &Path, object: &Path) {
    let mut cmd = Command::new(compiler);
    cmd.args(["-Wall", "-Werror", "-O2", "-march=gaudi2", "-Itpc"]);
    if Path::new(INCLUDE_DIR).is_dir() {
        cmd.arg(format!("-I{INCLUDE_DIR}"));
    }
    cmd.arg("-c").arg(source).arg("-o").arg(object);
    let output = cmd.output().expect("run tpc-clang");
    if !output.status.success() {
        panic!(
            "tpc-clang failed on {}:\n{}{}",
            source.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
