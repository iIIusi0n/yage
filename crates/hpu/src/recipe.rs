//! Compiled Synapse recipes and launch bindings.

use std::borrow::Cow;
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::time::Duration;

use synapse_sys as sys;

use crate::error::{Result, check, check_with, log_failure};
use crate::graph::{TensorSpec, invalid};
use crate::{Device, DeviceBuffer, Event, HostBuffer, Stream};

/// Launch tensor addresses must be 128-byte aligned.
const ADDRESS_ALIGN: u64 = 128;

/// Where a launch tensor lives: a device buffer and a byte offset into it.
#[derive(Clone, Copy, Debug)]
pub struct Binding<'a> {
    pub buffer: &'a DeviceBuffer,
    pub offset: u64,
}

impl<'a> Binding<'a> {
    pub fn new(buffer: &'a DeviceBuffer, offset: u64) -> Binding<'a> {
        Binding { buffer, offset }
    }
}

impl<'a> From<&'a DeviceBuffer> for Binding<'a> {
    fn from(buffer: &'a DeviceBuffer) -> Binding<'a> {
        Binding { buffer, offset: 0 }
    }
}

/// Pre-resolved launch bindings for one call site of a [`Recipe`]. Its name pointers point into that [`Recipe`]'s
/// `names`; `_buffers` keeps the bound allocations alive.
#[derive(Debug)]
pub struct PreparedLaunch {
    recipe_handle: sys::synRecipeHandle,
    info: RefCell<Vec<sys::synLaunchTensorInfo>>,
    _buffers: Vec<DeviceBuffer>,
}

// SAFETY: `PreparedLaunch` is only launched against the `Recipe` whose `handle` matches `recipe_handle` (which
// owns the immutable `CString` buffers pointed to by `info`); not `Sync`, so one thread at a time.
unsafe impl Send for PreparedLaunch {}

/// A compiled graph. Launches bind its external tensors, in declaration order, to device memory.
#[derive(Debug)]
pub struct Recipe {
    device: Device,
    handle: sys::synRecipeHandle,
    name: String,
    tensors: Vec<TensorSpec>,
    /// Tensors updated in place ([`crate::Graph::updated`]), with the position in `tensors` of the one they share.
    aliases: Vec<(TensorSpec, usize)>,
    /// Launch names and ids: `tensors`, then `aliases`.
    names: Vec<CString>,
    ids: Vec<u64>,
    prepared: Option<PreparedLaunch>,
    workspace_bytes: u64,
    compile_time: Duration,
}

// SAFETY: a Synapse recipe handle may be used from any thread, and the `*const c_char` in `Prepared::info` point
// into the heap buffers of `self.names`, which move with the recipe and are never modified. `Recipe` is not
// `Sync`, so one thread at a time.
unsafe impl Send for Recipe {}

impl Recipe {
    pub(crate) fn new(
        device: Device,
        handle: sys::synRecipeHandle,
        name: String,
        tensors: Vec<TensorSpec>,
        aliases: Vec<(TensorSpec, usize)>,
        names: Vec<CString>,
    ) -> Result<Recipe> {
        let mut recipe = Recipe {
            device,
            handle,
            name,
            ids: vec![0; names.len()],
            prepared: None,
            aliases,
            tensors,
            names,
            workspace_bytes: 0,
            compile_time: Duration::ZERO,
        };
        recipe.resolve()?;
        Ok(recipe)
    }

    pub(crate) fn set_compile_time(&mut self, compile_time: Duration) {
        self.compile_time = compile_time;
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The external tensors, in the order [`Recipe::launch`] binds them.
    pub fn tensors(&self) -> &[TensorSpec] {
        &self.tensors
    }

    /// Position of the external tensor `name` among [`Recipe::tensors`].
    pub fn index(&self, name: &str) -> Option<usize> {
        self.tensors.iter().position(|t| t.name == name)
    }

    /// Scratch memory a launch needs (internal tensors).
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    /// Time to compile the recipe.
    pub fn compile_time(&self) -> Duration {
        self.compile_time
    }

    fn resolve(&mut self) -> Result<()> {
        if !self.names.is_empty() {
            let mut names: Vec<*const c_char> = self.names.iter().map(|n| n.as_ptr()).collect();
            // SAFETY: `names` and `ids` both hold `self.names.len()` entries (tensors, then aliases); the strings
            // outlive the call.
            let status = unsafe {
                sys::synTensorRetrieveIds(self.handle, names.as_mut_ptr(), self.ids.as_mut_ptr(), names.len() as u32)
            };
            check(status, "synTensorRetrieveIds")?;
        }
        // SAFETY: valid recipe handle and out-pointer.
        check(unsafe { sys::synWorkspaceGetSize(&mut self.workspace_bytes, self.handle) }, "synWorkspaceGetSize")
    }

    /// Enqueues the recipe. `bindings` follow [`Recipe::tensors`]; `workspace` must hold at least
    /// [`Recipe::workspace_bytes`] and must not be used by a concurrent launch on another stream.
    pub fn launch(&self, stream: &Stream, workspace: Option<&DeviceBuffer>, bindings: &[Binding<'_>]) -> Result<()> {
        self.enqueue(stream, workspace, &self.launch_info(bindings)?)
    }

    fn address(&self, spec: &TensorSpec, binding: Binding<'_>) -> Result<u64> {
        let fits = binding.offset.checked_add(spec.bytes()).is_some_and(|end| end <= binding.buffer.size());
        if !fits {
            let (offset, size) = (binding.offset, binding.buffer.size());
            return Err(invalid(format!(
                "recipe {}: {} needs {} bytes at offset {offset} of a {size}-byte buffer",
                self.name,
                spec.name,
                spec.bytes()
            )));
        }
        let address = binding.buffer.address() + binding.offset;
        if !address.is_multiple_of(ADDRESS_ALIGN) {
            return Err(invalid(format!(
                "recipe {}: {} at {address:#x} is not 128-byte aligned",
                self.name, spec.name
            )));
        }
        Ok(address)
    }

    fn launch_info(&self, bindings: &[Binding<'_>]) -> Result<Vec<sys::synLaunchTensorInfo>> {
        if bindings.len() != self.tensors.len() {
            let n = self.tensors.len();
            return Err(invalid(format!("recipe {}: {} bindings for {n} tensors", self.name, bindings.len())));
        }
        let mut info = Vec::with_capacity(self.names.len());
        for (i, (spec, binding)) in self.tensors.iter().zip(bindings).enumerate() {
            let address = self.address(spec, *binding)?;
            info.push(sys::synLaunchTensorInfo {
                tensorName: self.names[i].as_ptr(),
                pTensorAddress: address,
                tensorType: sys::synTensorType::DATA_TENSOR,
                tensorSize: spec.synapse_sizes(),
                tensorId: self.ids[i],
            });
        }
        for (k, (spec, base)) in self.aliases.iter().enumerate() {
            let i = self.tensors.len() + k;
            info.push(sys::synLaunchTensorInfo {
                tensorName: self.names[i].as_ptr(),
                pTensorAddress: info[*base].pTensorAddress,
                tensorType: sys::synTensorType::DATA_TENSOR,
                tensorSize: spec.synapse_sizes(),
                tensorId: self.ids[i],
            });
        }
        Ok(info)
    }

    /// Resolve and validate bindings into a reusable [`PreparedLaunch`]. Buffer clones retain the allocations.
    pub fn prepare_launch(&self, bindings: &[Binding<'_>]) -> Result<PreparedLaunch> {
        Ok(PreparedLaunch {
            recipe_handle: self.handle,
            info: RefCell::new(self.launch_info(bindings)?),
            _buffers: bindings.iter().map(|b| b.buffer.clone()).collect(),
        })
    }

    /// Resolve and validate all default bindings once. Buffer clones retain the allocations.
    pub fn prepare(&mut self, bindings: &[Binding<'_>]) -> Result<()> {
        self.prepared = Some(self.prepare_launch(bindings)?);
        Ok(())
    }

    pub fn is_prepared(&self) -> bool {
        self.prepared.is_some()
    }

    pub fn clear_bindings(&mut self) {
        self.prepared = None;
    }

    /// Override only explicitly rebound addresses and their aliases for this launch.
    pub fn launch_prepared<'a, 'b>(
        &self,
        stream: &Stream,
        workspace: Option<&DeviceBuffer>,
        overrides: impl IntoIterator<Item = (&'a str, Binding<'b>)>,
    ) -> Result<()> {
        let prepared = self.prepared.as_ref().ok_or_else(|| invalid("recipe has no bindings".into()))?;
        self.launch_prepared_inner(
            stream,
            workspace,
            prepared,
            overrides.into_iter().map(|(name, binding)| {
                self.index(name).map(|i| (i, binding)).ok_or_else(|| invalid(format!("unknown binding {name}")))
            }),
        )
    }

    /// Launch using a caller-held [`PreparedLaunch`] (for recipes shared across multiple call sites) with optional
    /// tensor-index overrides.
    pub fn launch_with<'b>(
        &self,
        stream: &Stream,
        workspace: Option<&DeviceBuffer>,
        prepared: &PreparedLaunch,
        overrides: impl IntoIterator<Item = (usize, Binding<'b>)>,
    ) -> Result<()> {
        self.launch_prepared_inner(stream, workspace, prepared, overrides.into_iter().map(Ok))
    }

    fn launch_prepared_inner<'b>(
        &self,
        stream: &Stream,
        workspace: Option<&DeviceBuffer>,
        prepared: &PreparedLaunch,
        overrides: impl IntoIterator<Item = Result<(usize, Binding<'b>)>>,
    ) -> Result<()> {
        if prepared.recipe_handle != self.handle {
            return Err(invalid(format!("recipe {}: prepared launch belongs to another recipe", self.name)));
        }
        let mut info = prepared.info.borrow_mut();
        // Finish consuming and validating the caller's iterator before changing cached addresses.
        let mut stack = [(0usize, 0u64); 8];
        let mut count = 0usize;
        let mut spill = Vec::new();
        let mut push = |entry: (usize, u64)| {
            if count < stack.len() {
                stack[count] = entry;
                count += 1;
            } else {
                spill.push(entry);
            }
        };
        for item in overrides {
            let (i, binding) = item?;
            let spec = self.tensors.get(i).ok_or_else(|| invalid(format!("unknown binding index {i}")))?;
            let address = self.address(spec, binding)?;
            push((i, address));
            for (k, (_, base)) in self.aliases.iter().enumerate() {
                if *base == i {
                    push((self.tensors.len() + k, address));
                }
            }
        }
        for (i, address) in &mut stack[..count] {
            std::mem::swap(&mut info[*i].pTensorAddress, address);
        }
        for (i, address) in &mut spill {
            std::mem::swap(&mut info[*i].pTensorAddress, address);
        }
        let result = self.enqueue(stream, workspace, &info);
        for (i, address) in spill.into_iter().rev() {
            info[i].pTensorAddress = address;
        }
        for &(i, address) in stack[..count].iter().rev() {
            info[i].pTensorAddress = address;
        }
        result
    }

    fn enqueue(
        &self,
        stream: &Stream,
        workspace: Option<&DeviceBuffer>,
        info: &[sys::synLaunchTensorInfo],
    ) -> Result<()> {
        let workspace = match workspace {
            _ if self.workspace_bytes == 0 => 0,
            Some(ws) if ws.size() >= self.workspace_bytes => ws.address(),
            _ => return Err(invalid(format!("recipe {}: needs a {}-byte workspace", self.name, self.workspace_bytes))),
        };
        // SAFETY: the launch info is valid for the call; every bound buffer was checked to hold its tensor and
        // stays allocated until the work finishes (dropping a buffer synchronizes the device first).
        let status = unsafe {
            sys::synLaunchWithExternalEvents(
                stream.raw(),
                info.as_ptr(),
                info.len() as u32,
                workspace,
                self.handle,
                std::ptr::null_mut(),
                0,
                0,
            )
        };
        check_with(status, || Cow::Owned(format!("synLaunch {}", self.name)))
    }

    /// Allocates device buffers for all external tensors, uploading `inputs` by name and zeroing the rest.
    fn alloc_inputs(&self, stream: &Stream, inputs: &[(&str, &[u8])]) -> Result<Vec<DeviceBuffer>> {
        for (name, _) in inputs {
            if self.index(name).is_none() {
                return Err(invalid(format!("recipe {}: no external tensor {name}", self.name)));
            }
        }
        let mut buffers = Vec::with_capacity(self.tensors.len());
        for spec in &self.tensors {
            let bytes = spec.bytes();
            let buffer = DeviceBuffer::new(&self.device, bytes.max(1))?;
            match inputs.iter().find(|(name, _)| *name == spec.name) {
                Some((_, data)) => {
                    if data.len() as u64 != bytes {
                        let n = data.len();
                        return Err(invalid(format!("recipe {}: {n} bytes for {} ({bytes})", self.name, spec.name)));
                    }
                    let mut host = HostBuffer::new(&self.device, bytes)?;
                    host.as_bytes_mut().copy_from_slice(data);
                    stream.upload(&host, 0, &buffer, 0, bytes)?;
                    // The staging buffer is freed at the end of this scope.
                    stream.synchronize()?;
                }
                None => stream.zero(&buffer, 0, bytes)?,
            }
            buffers.push(buffer);
        }
        Ok(buffers)
    }

    /// Runs the recipe once on host data, for tests and tools: `inputs` gives the bytes of external tensors by name
    /// (others start as zeros); returns every external tensor's bytes after the launch, in [`Recipe::tensors`] order.
    pub fn run_on_host(&self, stream: &Stream, inputs: &[(&str, &[u8])]) -> Result<Vec<Vec<u8>>> {
        let buffers = self.alloc_inputs(stream, inputs)?;
        let workspace = DeviceBuffer::new(&self.device, self.workspace_bytes.max(1))?;
        let bindings: Vec<Binding<'_>> = buffers.iter().map(Binding::from).collect();
        self.launch(stream, Some(&workspace), &bindings)?;
        let mut outputs = Vec::with_capacity(buffers.len());
        for (spec, buffer) in self.tensors.iter().zip(&buffers) {
            let host = HostBuffer::new(&self.device, spec.bytes().max(1))?;
            stream.download(buffer, 0, &host, 0, spec.bytes())?;
            stream.synchronize()?;
            outputs.push(host.as_bytes()[..spec.bytes() as usize].to_vec());
        }
        Ok(outputs)
    }

    /// Mean device time of one launch over `reps` back-to-back launches on zeroed tensors, after one warm-up launch.
    pub fn benchmark(&self, stream: &Stream, reps: u32) -> Result<Duration> {
        self.benchmark_with(stream, reps, &[])
    }

    /// [`Recipe::benchmark`] with the bytes of some external tensors given by name, as in [`Recipe::run_on_host`].
    pub fn benchmark_with(&self, stream: &Stream, reps: u32, inputs: &[(&str, &[u8])]) -> Result<Duration> {
        let buffers = self.alloc_inputs(stream, inputs)?;
        let workspace = DeviceBuffer::new(&self.device, self.workspace_bytes.max(1))?;
        let bindings: Vec<Binding<'_>> = buffers.iter().map(Binding::from).collect();
        self.launch(stream, Some(&workspace), &bindings)?;
        let (start, end) = (Event::new(&self.device)?, Event::new(&self.device)?);
        start.record(stream)?;
        for _ in 0..reps.max(1) {
            self.launch(stream, Some(&workspace), &bindings)?;
        }
        end.record(stream)?;
        end.synchronize()?;
        Ok(Duration::from_secs_f64(Event::elapsed_ms(&start, &end)? / 1e3 / f64::from(reps.max(1))))
    }
}

impl Drop for Recipe {
    fn drop(&mut self) {
        // SAFETY: wait for launches that may still use the recipe, then destroy it exactly once.
        unsafe {
            log_failure(sys::synDeviceSynchronize(self.device.id()), "synDeviceSynchronize");
            log_failure(sys::synRecipeDestroy(self.handle), "synRecipeDestroy");
        }
    }
}
