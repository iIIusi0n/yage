//! Yage's TPC kernels. A module holds a kernel's glue (how the graph compiler runs its `tpc/` source), a builder that
//! adds it to an [`hpu::Graph`], and a CPU reference. The crate is both the shared library Synapse loads
//! ([`register`] it before acquiring the device) and a Rust library for hosts.

pub mod embed;
pub mod ffn;
pub mod fp8_gemm;
pub mod gdp;
mod glue;
pub mod moe;
pub mod mtp;
pub mod mxfp4;
pub mod mxfp8;
pub mod norm;
pub mod probe;
pub mod sample;
pub mod smqa;
pub mod vit;
pub mod wide;

use std::path::PathBuf;

mod elfs {
    include!(concat!(env!("OUT_DIR"), "/elfs.rs"));
}

/// Every kernel the library serves, grouped by module.
static KERNELS: &[&[glue::Kernel]] = &[
    &[
        mxfp4::KERNEL,
        ffn::KERNEL,
        embed::KERNEL,
        probe::KERNEL,
        probe::CLOCK,
        probe::CODE,
        probe::CODE_B,
        probe::CODE_S,
        mtp::KERNEL,
        mtp::QUANT,
        mtp::WINDOW,
    ],
    &sample::KERNELS,
    &fp8_gemm::KERNELS,
    &norm::KERNELS,
    &wide::KERNELS,
    &gdp::KERNELS,
    &moe::KERNELS,
    &smqa::fp8::KERNELS,
    &smqa::dsa::KERNELS,
    &smqa::attend::KERNELS,
    &vit::KERNELS,
];

/// `1 / (1 + exp(-x))`, rounded to f32 from f64, shared by CPU kernel references.
pub(crate) fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + (-f64::from(x)).exp())) as f32
}

pub(crate) fn kernels() -> impl Iterator<Item = &'static glue::Kernel> {
    KERNELS.iter().flat_map(|group| group.iter())
}

/// File name of the kernel library Cargo builds.
pub const LIBRARY_NAME: &str = "libyage_kernels.so";
/// Overrides where [`library_path`] looks.
pub const LIBRARY_ENV: &str = "YAGE_KERNELS";

/// The kernel library: `$YAGE_KERNELS` if set, else next to the running executable or one directory up (Cargo puts
/// examples one level below the library). Cargo only places the library there when it is a requested target, as in
/// `cargo build --release --all-targets`.
pub fn library_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(LIBRARY_ENV) {
        return Some(PathBuf::from(path));
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).take(2).map(|dir| dir.join(LIBRARY_NAME)).find(|path| path.is_file())
}

/// Adds the kernel library to `GC_KERNEL_PATH` and returns its path.
///
/// # Safety
/// As [`hpu::add_kernel_libraries`]: call it at the start of `main`, before other threads exist.
pub unsafe fn register() -> std::io::Result<PathBuf> {
    let path = library_path().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{LIBRARY_NAME} not found: build it (cargo build --release --all-targets) or set {LIBRARY_ENV}"),
        )
    })?;
    // SAFETY: forwarded from the caller.
    unsafe { hpu::add_kernel_libraries(&[&path]) };
    Ok(path)
}
