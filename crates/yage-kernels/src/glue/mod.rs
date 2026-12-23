//! The kernel library's side of the Synapse glue interface (`tpc_kernel_lib_interface.h`): the graph compiler asks
//! [`GetKernelGuids`] which GUIDs the library serves and calls [`InstantiateTpcKernel`] for each node with one. A
//! [`Kernel`] checks the node's tensors and returns an [`Instance`], which this module writes back with the ELF.
//!
//! Sizes here are in TPC order: dimension 0 is the fastest-changing one, the reverse of `hpu::Graph` shapes.

#[allow(clippy::undocumented_unsafe_blocks, missing_debug_implementations, unsafe_op_in_unsafe_fn, unused_imports)]
mod ffi;

use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(crate) use ffi::root::tpc_lib_api as api;

use crate::kernels;

#[derive(Debug)]
pub(crate) struct Kernel {
    /// At most 30 characters (a `synNodeCreate` limit).
    pub guid: &'static str,
    /// The tpc-clang object; empty in builds without the TPC compiler.
    pub elf: &'static [u8],
    pub instantiate: fn(&Node<'_>) -> Result<Instance, Refusal>,
    /// (output, input) pairs: the output is the input updated in place, in the input's memory. Required for a kernel
    /// that writes only part of a tensor: the compiler treats a plain output's memory as free until the kernel runs.
    pub in_place: &'static [(usize, usize)],
}

/// Why a kernel cannot run a node; the graph compiler reports the code, the reason goes to stderr.
#[derive(Debug)]
pub(crate) struct Refusal {
    code: api::GlueCodeReturn,
    reason: String,
}

impl Refusal {
    pub fn input_count(reason: impl Into<String>) -> Refusal {
        Refusal { code: api::GlueCodeReturn::GLUE_INCOMPATIBLE_INPUT_COUNT, reason: reason.into() }
    }
    pub fn output_count(reason: impl Into<String>) -> Refusal {
        Refusal { code: api::GlueCodeReturn::GLUE_INCOMPATIBLE_OUTPUT_COUNT, reason: reason.into() }
    }
    pub fn dtype(reason: impl Into<String>) -> Refusal {
        Refusal { code: api::GlueCodeReturn::GLUE_INCOMPATIBLE_DATA_TYPE, reason: reason.into() }
    }
    pub fn shape(reason: impl Into<String>) -> Refusal {
        Refusal { code: api::GlueCodeReturn::GLUE_INCOMPATIBLE_INPUT_SIZE, reason: reason.into() }
    }
    pub fn params(reason: impl Into<String>) -> Refusal {
        Refusal { code: api::GlueCodeReturn::GLUE_UNSUPPORTED_LAYER_CONFIGURATION, reason: reason.into() }
    }
}

pub(crate) fn expect_sizes(what: &str, got: &[u64], want: &[u64]) -> Result<(), Refusal> {
    if got == want { Ok(()) } else { Err(Refusal::shape(format!("{what} has sizes {got:?}, expected {want:?}"))) }
}

/// A node the graph compiler asks a kernel to run.
#[derive(Debug)]
pub(crate) struct Node<'a> {
    pub inputs: Vec<Tensor<'a>>,
    pub outputs: Vec<Tensor<'a>>,
    params: &'a [u8],
}

#[derive(Clone, Copy)]
pub(crate) struct Tensor<'a> {
    raw: &'a api::Tensor,
}

impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor").field("dtype", &self.dtype().0).field("sizes", &self.sizes()).finish()
    }
}

impl Tensor<'_> {
    pub fn dtype(&self) -> api::TensorDataType {
        self.raw.geometry.dataType
    }

    /// Sizes, fastest-changing dimension first.
    pub fn sizes(&self) -> &[u64] {
        let dims = (self.raw.geometry.dims as usize).min(self.raw.geometry.maxSizes.len());
        &self.raw.geometry.maxSizes[..dims]
    }
}

impl<'a> Node<'a> {
    /// The node's parameter struct, if the node carries exactly `size_of::<P>()` bytes.
    pub fn params<P: bytemuck::AnyBitPattern>(&self) -> Option<P> {
        (self.params.len() == size_of::<P>()).then(|| bytemuck::pod_read_unaligned(self.params))
    }

    pub fn expect(&self, inputs: &[api::TensorDataType], outputs: &[api::TensorDataType]) -> Result<(), Refusal> {
        if self.inputs.len() != inputs.len() {
            return Err(Refusal::input_count(format!("{} inputs, expected {}", self.inputs.len(), inputs.len())));
        }
        if self.outputs.len() != outputs.len() {
            return Err(Refusal::output_count(format!("{} outputs, expected {}", self.outputs.len(), outputs.len())));
        }
        let actual = self.inputs.iter().chain(&self.outputs).map(Tensor::dtype);
        for (i, (got, want)) in actual.zip(inputs.iter().chain(outputs)).enumerate() {
            if got != *want {
                return Err(Refusal::dtype(format!("tensor {i} has data type {:#x}, expected {:#x}", got.0, want.0)));
            }
        }
        Ok(())
    }
}

/// TPC engines on a Gaudi2: the member count of work-list kernels ([`Access::Whole`]), so that every engine gets one.
pub(crate) const TPCS: u64 = 24;

/// How the members of the index space divide the work.
#[derive(Debug)]
pub(crate) struct Instance {
    /// Index-space size per dimension (at most 5).
    pub index_space: Vec<u64>,
    pub inputs: Vec<Access>,
    pub outputs: Vec<Access>,
    /// The kernel's scalar `main` arguments after its tensors (f32 as bits).
    pub scalars: Vec<u32>,
}

/// Which part of a tensor an index-space member reads or writes.
#[derive(Clone, Debug)]
pub(crate) enum Access {
    /// Any member may touch any element. With a one-dimensional index space and every tensor `Whole`, the kernel is
    /// a work list: one member per TPC partition, each choosing its own work (see [`TPCS`]).
    Whole,
    /// One [`DimMap`] per tensor dimension, fastest first.
    Tiled(Vec<DimMap>),
}

/// Member `i` (along index-space dimension `index_dim`) touches elements `[step*i + first, step*i + last]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DimMap {
    pub index_dim: u32,
    pub step: f32,
    pub first: f32,
    pub last: f32,
}

impl DimMap {
    /// Member `i` owns elements `[size*i, size*(i+1))`.
    pub fn tile(index_dim: u32, size: u64) -> DimMap {
        DimMap { index_dim, step: size as f32, first: 0.0, last: (size - 1) as f32 }
    }

    /// Every member touches all `size` elements of the dimension.
    pub fn all(size: u64) -> DimMap {
        DimMap { index_dim: 0, step: 0.0, first: 0.0, last: (size - 1) as f32 }
    }
}

/// # Safety
/// `params` must be a valid `HabanaKernelParams` whose tensor arrays and node parameters live for `'a`.
unsafe fn node<'a>(params: &'a api::HabanaKernelParams) -> Node<'a> {
    let tensors = |ptr: *const api::Tensor, n: u32| -> Vec<Tensor<'a>> {
        if ptr.is_null() || n == 0 {
            return Vec::new();
        }
        // SAFETY: the compiler passes arrays of `inputTensorNr`/`outputTensorNr` tensors that live for `'a`.
        unsafe { std::slice::from_raw_parts(ptr, n as usize) }.iter().map(|raw| Tensor { raw }).collect()
    };
    let user = params.nodeParams;
    let bytes = if user.nodeParams.is_null() || user.nodeParamsSize == 0 {
        &[][..]
    } else {
        // SAFETY: the compiler passes the user's parameter bytes with their size.
        unsafe { std::slice::from_raw_parts(user.nodeParams.cast::<u8>(), user.nodeParamsSize as usize) }
    };
    Node {
        inputs: tensors(params.inputTensors, params.inputTensorNr),
        outputs: tensors(params.outputTensors, params.outputTensorNr),
        params: bytes,
    }
}

/// Writes `instance` and the ELF into the compiler's instantiation struct.
///
/// # Safety
/// `out` must be the compiler's instantiation struct for a node with `inputs`/`outputs` tensors: its access
/// pattern arrays hold that many entries and its ELF buffer holds `kernel.elfSize` bytes.
unsafe fn write(
    out: &mut api::HabanaKernelInstantiation,
    instance: &Instance,
    kernel: &Kernel,
    inputs: usize,
    outputs: usize,
) -> api::GlueCodeReturn {
    let elf = kernel.elf;
    let capacity = out.kernel.elfSize as usize;
    out.kernel.elfSize = elf.len() as u32;
    if capacity < elf.len() || out.kernel.kernelElf.is_null() {
        return api::GlueCodeReturn::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    if instance.index_space.is_empty() || instance.index_space.len() > out.indexSpaceGeometry.len() {
        return api::GlueCodeReturn::GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    }
    if instance.inputs.len() != inputs
        || instance.outputs.len() != outputs
        || instance.scalars.len() > out.kernel.scalarParams.len()
    {
        return api::GlueCodeReturn::GLUE_FAILED;
    }
    out.indexSpaceRank = instance.index_space.len() as u32;
    out.indexSpaceGeometry[..instance.index_space.len()].copy_from_slice(&instance.index_space);
    // A work list (one index dimension, every tensor whole): each member picks its own share of the work, so the
    // compiler must give every member a partition of its own (dimension 0, counted from 1) rather than its own split.
    if instance.index_space.len() == 1
        && instance.inputs.iter().chain(&instance.outputs).all(|a| matches!(a, Access::Whole))
    {
        out.preferredSplitDim = 1;
    }
    // SAFETY: per the contract, the pattern arrays hold one entry per tensor.
    let (input_patterns, output_patterns) = unsafe {
        (
            std::slice::from_raw_parts_mut(out.inputTensorAccessPattern, inputs),
            std::slice::from_raw_parts_mut(out.outputTensorAccessPattern, outputs),
        )
    };
    for (pattern, access) in
        input_patterns.iter_mut().chain(output_patterns.iter_mut()).zip(instance.inputs.iter().chain(&instance.outputs))
    {
        match access {
            // SAFETY: the bitfield union is plain `u32` storage; `allRequired` is bit 0.
            Access::Whole => unsafe { pattern.__bindgen_anon_1.Value |= 1 },
            Access::Tiled(dims) => {
                // SAFETY: as above.
                unsafe { pattern.__bindgen_anon_1.Value &= !1 };
                for (mapping, dim) in pattern.mapping.iter_mut().zip(dims) {
                    mapping.indexSpaceDim = dim.index_dim;
                    mapping.a = dim.step;
                    mapping.start_b = dim.first;
                    mapping.end_b = dim.last;
                }
            }
        }
    }
    for &(output, input) in kernel.in_place {
        // SAFETY: as above; the bitfield accessors write the reuse mask and its binding flag.
        let bits = unsafe { &mut output_patterns[output].__bindgen_anon_1.__bindgen_anon_1 };
        bits.set_inputsReusability(bits.inputsReusability() | 1 << input);
        bits.set_inputReusabilityBinding(1);
    }
    out.kernel.paramsNr = instance.scalars.len() as u32;
    out.kernel.scalarParams[..instance.scalars.len()].copy_from_slice(&instance.scalars);
    // SAFETY: checked above that the compiler's buffer holds the whole ELF.
    unsafe { std::ptr::copy_nonoverlapping(elf.as_ptr(), out.kernel.kernelElf.cast::<u8>(), elf.len()) };
    api::GlueCodeReturn::GLUE_SUCCESS
}

/// Glue entry point: the GUIDs this library serves on `device`.
///
/// # Safety
/// Called by the graph compiler with a valid `count`, and `guids` null or holding `*count` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GetKernelGuids(
    device: api::DeviceId,
    count: *mut u32,
    guids: *mut api::GuidInfo,
) -> api::GlueCodeReturn {
    if count.is_null() {
        return api::GlueCodeReturn::GLUE_FAILED;
    }
    // SAFETY: checked non-null; the compiler owns it for the call.
    let count = unsafe { &mut *count };
    if device != api::DeviceId::DEVICE_ID_GAUDI2 {
        *count = 0;
        return api::GlueCodeReturn::GLUE_SUCCESS;
    }
    let capacity = *count as usize;
    let total = kernels().count();
    *count = total as u32;
    if guids.is_null() || capacity == 0 {
        return api::GlueCodeReturn::GLUE_SUCCESS;
    }
    if capacity < total {
        return api::GlueCodeReturn::GLUE_FAILED;
    }
    // SAFETY: the compiler's array holds `capacity` entries.
    let guids = unsafe { std::slice::from_raw_parts_mut(guids, total) };
    for (info, kernel) in guids.iter_mut().zip(kernels()) {
        // SAFETY: `GuidInfo` is plain data, valid when zeroed.
        *info = unsafe { std::mem::zeroed() };
        for (dst, src) in info.name.iter_mut().zip(kernel.guid.bytes()) {
            *dst = src as _;
        }
    }
    api::GlueCodeReturn::GLUE_SUCCESS
}

/// Glue entry point: how to run one node with one of our GUIDs.
///
/// # Safety
/// Called by the graph compiler with valid `params` and `instance` for the node.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn InstantiateTpcKernel(
    params: *const api::HabanaKernelParams,
    instance: *mut api::HabanaKernelInstantiation,
) -> api::GlueCodeReturn {
    if params.is_null() || instance.is_null() {
        return api::GlueCodeReturn::GLUE_FAILED;
    }
    // SAFETY: valid for the call per the interface.
    let (params, out) = unsafe { (&*params, &mut *instance) };
    // SAFETY: `name` is a NUL-terminated array of MAX_NODE_NAME characters.
    let guid = unsafe { CStr::from_ptr(params.guid.name.as_ptr()) }.to_string_lossy();
    let Some(kernel) = kernels().find(|k| k.guid == guid) else {
        return api::GlueCodeReturn::GLUE_NODE_NOT_FOUND;
    };
    if kernel.elf.is_empty() {
        eprintln!("yage-kernels: {guid}: built without tpc-clang, no kernel binary");
        return api::GlueCodeReturn::GLUE_FAILED;
    }
    // A panic must not unwind into the compiler.
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the compiler's node description is valid for the call.
        let node = unsafe { node(params) };
        let instance = (kernel.instantiate)(&node)?;
        if kernel.in_place.iter().any(|&(o, i)| o >= node.outputs.len() || i >= node.inputs.len().min(16)) {
            return Err(Refusal::output_count("in-place pair outside the node's tensors"));
        }
        // SAFETY: the compiler sized the pattern arrays for this node's tensors.
        Ok::<_, Refusal>(unsafe { write(out, &instance, kernel, node.inputs.len(), node.outputs.len()) })
    }));
    match result {
        Ok(Ok(code)) => code,
        Ok(Err(refusal)) => {
            eprintln!("yage-kernels: {guid}: {}", refusal.reason);
            refusal.code
        }
        Err(_) => {
            eprintln!("yage-kernels: {guid}: instantiation panicked");
            api::GlueCodeReturn::GLUE_FAILED
        }
    }
}

/// Glue entry point: shape inference, only needed for dynamic shapes, which Yage's kernels do not use.
///
/// # Safety
/// Called by the graph compiler; the arguments are not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GetShapeInference(
    _device: api::DeviceId,
    _params: *const api::ShapeInferenceParams,
    _output: *mut api::ShapeInferenceOutput,
) -> api::GlueCodeReturn {
    api::GlueCodeReturn::GLUE_SUCCESS
}
