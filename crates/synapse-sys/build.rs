//! Links libSynapse from SynapseAI (default /usr/lib/habanalabs; override with SYNAPSE_LIB_DIR).
fn main() {
    println!("cargo:rerun-if-env-changed=SYNAPSE_LIB_DIR");
    let dir = std::env::var("SYNAPSE_LIB_DIR").unwrap_or_else(|_| "/usr/lib/habanalabs".into());
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=Synapse");
}
