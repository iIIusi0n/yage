//! Synapse graphs: tensors and nodes, compiled into a [`Recipe`].
//!
//! Shapes are written outermost first, as in PyTorch; Synapse and TPC kernels see them reversed (dim 0 is the
//! fastest-changing one).

use std::collections::HashSet;
use std::ffi::CString;
use std::fmt::Write as _;
use std::time::Instant;

use synapse_sys as sys;

use crate::error::{Error, Result, check, check_with, log_failure};
use crate::recipe::Recipe;
use crate::{DType, Device};

/// Synapse tensors have at most 5 dimensions in the APIs Yage uses.
const MAX_RANK: usize = 5;
/// `synNodeCreate` limits a GUID to 30 characters.
const MAX_GUID_LEN: usize = 30;

/// A tensor of a [`Graph`]: external tensors are bound to caller memory at launch, internal ones live in the
/// recipe's workspace.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    /// Outermost dimension first.
    pub shape: Vec<u64>,
    pub external: bool,
}

impl TensorSpec {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> u64 {
        self.elements() * self.dtype.size_bytes()
    }

    /// Synapse's size array: fastest-changing dimension first, unused entries zero.
    pub(crate) fn synapse_sizes(&self) -> [sys::TSize; 25] {
        let mut sizes = [0; 25];
        for (dst, &dim) in sizes.iter_mut().zip(self.shape.iter().rev()) {
            *dst = dim;
        }
        sizes
    }
}

/// Handle to a tensor of the [`Graph`] that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(usize);

#[derive(Debug)]
struct Node {
    guid: String,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    params: Vec<u8>,
}

/// A graph under construction. [`Graph::compile`] consumes it.
#[derive(Debug)]
pub struct Graph {
    device: Device,
    tensors: Vec<TensorSpec>,
    names: HashSet<String>,
    nodes: Vec<Node>,
    cuts: Vec<usize>,
    /// (tensor, the external tensor whose memory it is): see [`Graph::updated`].
    aliases: Vec<(TensorId, TensorId)>,
}

/// A reusable subgraph and its external tensor names in launch order.
#[derive(Debug)]
pub struct Section {
    pub graph: Graph,
    pub bindings: Vec<String>,
    pub signature: [u8; 32],
}

impl Graph {
    pub fn new(device: &Device) -> Graph {
        Graph {
            device: device.clone(),
            tensors: Vec::new(),
            names: HashSet::new(),
            nodes: Vec::new(),
            cuts: Vec::new(),
            aliases: Vec::new(),
        }
    }

    /// A tensor bound to caller memory at every launch: a graph input, output or persistent state.
    pub fn external(&mut self, name: &str, dtype: DType, shape: &[u64]) -> Result<TensorId> {
        self.tensor(name, dtype, shape, true)
    }

    /// The external tensor `of` after a node updates it in place: the same caller memory under the name `name`,
    /// bound with `of` at launch and not listed in [`Recipe::tensors`]. Later readers take this tensor, so they run
    /// after the update. Synapse needs both tensors: it treats a plain output's memory as free until the node runs,
    /// and copies the input of an in-place output first.
    pub fn updated(&mut self, of: TensorId, name: &str) -> Result<TensorId> {
        let spec = self.spec(of).clone();
        if !spec.external || self.aliases.iter().any(|&(alias, _)| alias == of) {
            return Err(invalid(format!("updated {name}: {} must be a plain external tensor", spec.name)));
        }
        let id = self.tensor(name, spec.dtype, &spec.shape, true)?;
        self.aliases.push((id, of));
        Ok(id)
    }

    /// A tensor that only lives inside the graph, in the recipe's workspace.
    pub fn internal(&mut self, name: &str, dtype: DType, shape: &[u64]) -> Result<TensorId> {
        self.tensor(name, dtype, shape, false)
    }

    fn tensor(&mut self, name: &str, dtype: DType, shape: &[u64], external: bool) -> Result<TensorId> {
        if name.is_empty() || name.contains('\0') {
            return Err(invalid(format!("tensor name {name:?} must be non-empty without NUL")));
        }
        if shape.is_empty() || shape.len() > MAX_RANK || shape.contains(&0) {
            return Err(invalid(format!("tensor {name}: shape {shape:?} needs rank 1..={MAX_RANK}, no zero dims")));
        }
        if !self.names.insert(name.to_owned()) {
            return Err(invalid(format!("duplicate tensor name {name}")));
        }
        self.tensors.push(TensorSpec { name: name.to_owned(), dtype, shape: shape.to_vec(), external });
        Ok(TensorId(self.tensors.len() - 1))
    }

    pub fn find(&self, name: &str) -> Option<TensorId> {
        self.tensors.iter().position(|t| t.name == name).map(TensorId)
    }

    /// Panics if `id` comes from another graph.
    pub fn spec(&self, id: TensorId) -> &TensorSpec {
        &self.tensors[id.0]
    }

    /// Any SDK or custom TPC kernel by GUID. `params` is the kernel's parameter struct, passed to its glue code
    /// byte for byte.
    pub fn node(&mut self, guid: &str, inputs: &[TensorId], outputs: &[TensorId], params: &[u8]) -> Result<()> {
        if guid.is_empty() || guid.len() > MAX_GUID_LEN || guid.contains('\0') {
            return Err(invalid(format!("GUID {guid:?} must be 1..={MAX_GUID_LEN} characters")));
        }
        if let Some(bad) = inputs.iter().chain(outputs).find(|id| id.0 >= self.tensors.len()) {
            return Err(invalid(format!("{guid}: tensor id {} is not from this graph", bad.0)));
        }
        let node =
            Node { guid: guid.to_owned(), inputs: inputs.to_vec(), outputs: outputs.to_vec(), params: params.to_vec() };
        self.nodes.push(node);
        Ok(())
    }

    /// `out = op(a) · op(b)` on the MME with FP32 accumulation, where `op` optionally transposes a rank-2 operand.
    pub fn gemm(
        &mut self,
        a: TensorId,
        b: TensorId,
        out: TensorId,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<()> {
        let [m, k] = self.matrix(a, transpose_a)?;
        let [kb, n] = self.matrix(b, transpose_b)?;
        let [om, on] = self.matrix(out, false)?;
        if k != kb || [om, on] != [m, n] {
            return Err(invalid(format!("gemm: [{m}, {k}] x [{kb}, {n}] cannot produce [{om}, {on}]")));
        }
        self.node("gemm", &[a, b], &[out], &gemm_params(transpose_a, transpose_b))
    }

    /// [`Graph::gemm`] over matching leading (batch) dimensions.
    pub fn batch_gemm(
        &mut self,
        a: TensorId,
        b: TensorId,
        out: TensorId,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<()> {
        let rank = self.spec(a).shape.len();
        if rank < 3 || self.spec(b).shape.len() != rank || self.spec(out).shape.len() != rank {
            return Err(invalid("batch_gemm: operands need the same rank, at least 3".into()));
        }
        let (lhs, rhs, dst) = (&self.spec(a).shape, &self.spec(b).shape, &self.spec(out).shape);
        let (r, c) = (rank - 2, rank - 1);
        let (m, k) = if transpose_a { (lhs[c], lhs[r]) } else { (lhs[r], lhs[c]) };
        let (kb, n) = if transpose_b { (rhs[c], rhs[r]) } else { (rhs[r], rhs[c]) };
        let batch_ok = lhs[..r]
            .iter()
            .zip(&rhs[..r])
            .zip(&dst[..r])
            .all(|((&ld, &rd), &dd)| (ld == rd || ld == 1 || rd == 1) && dd == ld.max(rd));
        if !batch_ok || k != kb || dst[r..] != [m, n] {
            return Err(invalid(format!("batch_gemm: incompatible shapes {lhs:?}, {rhs:?} and {dst:?}")));
        }
        self.node("batch_gemm", &[a, b], &[out], &gemm_params(transpose_a, transpose_b))
    }

    /// Reinterprets `input` with the shape of `output` (same dtype and element count).
    pub fn reshape(&mut self, input: TensorId, output: TensorId) -> Result<()> {
        let (i, o) = (self.spec(input), self.spec(output));
        if i.dtype != o.dtype || i.elements() != o.elements() {
            return Err(invalid(format!("reshape: {} {:?} does not fit {} {:?}", i.name, i.shape, o.name, o.shape)));
        }
        self.node("reshape", &[input], &[output], &[])
    }

    /// The bytes of `input` as `output`'s element type: a view, without a copy. The innermost dimension scales by
    /// the ratio of the element sizes, the others match.
    pub fn reinterpret(&mut self, input: TensorId, output: TensorId) -> Result<()> {
        let (i, o) = (self.spec(input), self.spec(output));
        let (Some((&i_last, i_lead)), Some((&o_last, o_lead))) = (i.shape.split_last(), o.shape.split_last()) else {
            return Err(invalid(format!("reinterpret: {} and {} need a dimension", i.name, o.name)));
        };
        if i_lead != o_lead || i_last * i.dtype.size_bytes() != o_last * o.dtype.size_bytes() {
            return Err(invalid(format!(
                "reinterpret: {} {:?} {:?} is not a view of {:?} {:?}",
                o.name, o.dtype, o.shape, i.dtype, i.shape
            )));
        }
        self.node("reinterpret_cast", &[input], &[output], &[])
    }

    /// Concatenates `inputs` along `axis` (outermost-first) into `output`.
    pub fn concat(&mut self, inputs: &[TensorId], output: TensorId, axis: usize) -> Result<()> {
        let out = self.spec(output);
        let rank = out.shape.len();
        if inputs.is_empty() || axis >= rank {
            return Err(invalid(format!("concat: {} inputs, axis {axis} for rank {rank}", inputs.len())));
        }
        let mut sum = 0u64;
        for &id in inputs {
            let s = self.spec(id);
            if s.dtype != out.dtype || s.shape.len() != rank {
                return Err(invalid(format!("concat: {} {:?} incompatible with {:?}", s.name, s.shape, out.shape)));
            }
            for d in 0..rank {
                if d == axis {
                    sum += s.shape[d];
                } else if s.shape[d] != out.shape[d] {
                    return Err(invalid(format!("concat: {} {:?} incompatible with {:?}", s.name, s.shape, out.shape)));
                }
            }
        }
        if sum != out.shape[axis] {
            return Err(invalid(format!("concat: axis {axis} sum {sum} != {}", out.shape[axis])));
        }
        let syn_axis = (rank - 1 - axis) as u32;
        const _: () = assert!(std::mem::size_of::<sys::synConcatenateParams>() == 4);
        self.node("concat", inputs, &[output], bytemuck::bytes_of(&syn_axis))
    }

    /// Rows `start..start + n` of `input` `[R, C]` into `output` `[n, C]` (the Synapse `slice` node).
    pub fn slice_rows(&mut self, input: TensorId, output: TensorId, start: u64) -> Result<()> {
        let (i, o) = (self.spec(input), self.spec(output));
        let (&[rows, cols], &[n, out_cols]) = (&i.shape[..], &o.shape[..]) else {
            return Err(invalid(format!("slice_rows: {} and {} must be rank 2", i.name, o.name)));
        };
        if i.dtype != o.dtype || cols != out_cols || start + n > rows {
            return Err(invalid(format!(
                "slice_rows: rows {start}..+{n} of {} {:?} into {:?}",
                i.name, i.shape, o.shape
            )));
        }
        // synSliceParams: axes, starts, ends, steps, 5 x u32 each, in Synapse dimension order (0 = columns).
        let mut params = [0u32; 20];
        params[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
        params[10..15].copy_from_slice(&[cols as u32, (start + n) as u32, 1, 1, 1]);
        params[5 + 1] = start as u32;
        params[15..].fill(1);
        const _: () = assert!(std::mem::size_of::<sys::synSliceParams>() == 80);
        self.node("slice", &[input], &[output], bytemuck::cast_slice(&params))
    }

    fn matrix(&self, id: TensorId, transpose: bool) -> Result<[u64; 2]> {
        match self.spec(id).shape[..] {
            [rows, cols] if transpose => Ok([cols, rows]),
            [rows, cols] => Ok([rows, cols]),
            _ => Err(invalid(format!("gemm: {} must be rank 2", self.spec(id).name))),
        }
    }

    /// End a separately compilable section. Ordinary compile ignores these markers.
    pub fn boundary(&mut self) {
        let end = self.nodes.len();
        if end > self.cuts.last().copied().unwrap_or(0) {
            self.cuts.push(end);
        }
    }

    /// Whether at least one boundary separates two nonempty groups of nodes.
    pub fn has_sections(&self) -> bool {
        self.cuts.first().is_some_and(|&cut| cut < self.nodes.len())
    }

    /// Split a forward pass at explicit boundaries. Local tensor numbers describe the
    /// program independently of layer names. Each invocation retains its own bindings.
    pub fn sections(mut self) -> Result<Vec<Section>> {
        self.boundary();
        let mut first = vec![usize::MAX; self.tensors.len()];
        let mut last = vec![0; self.tensors.len()];
        let mut start = 0;
        for (i, &end) in self.cuts.iter().enumerate() {
            for n in &self.nodes[start..end] {
                for &TensorId(t) in n.inputs.iter().chain(&n.outputs) {
                    first[t] = first[t].min(i);
                    last[t] = i;
                }
            }
            start = end;
        }

        // A crossing activation needs a distinct buffer through its last reader.
        // Number the largest first so the same slots work for all prompt lengths.
        let mut crossing: Vec<_> =
            (0..self.tensors.len()).filter(|&t| !self.tensors[t].external && first[t] < last[t]).collect();
        crossing.sort_by_key(|&t| std::cmp::Reverse(self.tensors[t].bytes()));
        let mut slots: Vec<Vec<std::ops::RangeInclusive<usize>>> = Vec::new();
        for t in crossing {
            let slot = slots
                .iter()
                .position(|ranges| ranges.iter().all(|r| last[t] < *r.start() || first[t] > *r.end()))
                .unwrap_or(slots.len());
            if slot == slots.len() {
                slots.push(Vec::new());
            }
            slots[slot].push(first[t]..=last[t]);
            self.tensors[t].external = true;
            self.tensors[t].name = format!("section.scratch.{slot}");
        }

        let mut base = vec![None; self.tensors.len()];
        for &(a, b) in &self.aliases {
            base[a.0] = Some(b);
        }
        let mut result = Vec::new();
        let mut ids = vec![None; self.tensors.len()];
        let mut start = 0;
        for (i, &end) in self.cuts.iter().enumerate() {
            let mut graph = Graph::new(&self.device);
            let mut bindings = Vec::new();
            let nodes = &self.nodes[start..end];
            for node in nodes {
                for &TensorId(t) in node.inputs.iter().chain(&node.outputs) {
                    if ids[t].is_some() {
                        continue;
                    }
                    let spec = &self.tensors[t];
                    let local = format!("t{}", graph.tensors.len());
                    let id = if let Some(of) = base[t] {
                        if first[t] == i {
                            let input =
                                ids[of.0].ok_or_else(|| invalid("section starts inside an in-place update".into()))?;
                            graph.updated(input, &local)?
                        } else {
                            // This section only reads a previous section's updated cache.
                            bindings.push(self.spec(of).name.clone());
                            graph.external(&local, spec.dtype, &spec.shape)?
                        }
                    } else if spec.external {
                        bindings.push(spec.name.clone());
                        graph.external(&local, spec.dtype, &spec.shape)?
                    } else {
                        graph.internal(&local, spec.dtype, &spec.shape)?
                    };
                    ids[t] = Some(id);
                }
                let remap = |list: &[TensorId]| list.iter().map(|id| ids[id.0].unwrap()).collect::<Vec<_>>();
                graph.node(&node.guid, &remap(&node.inputs), &remap(&node.outputs), &node.params)?;
            }
            for node in nodes {
                for id in node.inputs.iter().chain(&node.outputs) {
                    ids[id.0] = None;
                }
            }
            let signature = *blake3::hash(&graph.signature()).as_bytes();
            result.push(Section { graph, bindings, signature });
            start = end;
        }
        Ok(result)
    }

    /// Compiles the graph.
    pub fn compile(self, name: &str) -> Result<Recipe> {
        if name.is_empty() || name.contains(['/', '\0']) {
            return Err(invalid(format!("recipe name {name:?} must be non-empty without '/' or NUL")));
        }
        if self.nodes.is_empty() {
            return Err(invalid(format!("recipe {name}: graph has no nodes")));
        }
        let start = Instant::now();
        let handle = self.build(name)?;
        let is_alias = |i: usize| self.aliases.iter().any(|&(alias, _)| alias.0 == i);
        let bound: Vec<usize> = (0..self.tensors.len()).filter(|&i| self.tensors[i].external && !is_alias(i)).collect();
        // Aliases follow the bound tensors in the launch list, each with the position of the tensor it shares.
        let aliases: Vec<(usize, usize)> = self
            .aliases
            .iter()
            .map(|&(alias, of)| (alias.0, bound.iter().position(|&b| b == of.0).expect("an alias's base is bound")))
            .collect();
        let names: Vec<CString> = bound
            .iter()
            .chain(aliases.iter().map(|(a, _)| a))
            .map(|&i| CString::new(self.tensors[i].name.as_str()).expect("checked in Graph::tensor"))
            .collect();
        let mut recipe = Recipe::new(
            self.device,
            handle,
            name.to_owned(),
            bound.iter().map(|&i| self.tensors[i].clone()).collect(),
            aliases.iter().map(|&(a, base)| (self.tensors[a].clone(), base)).collect(),
            names,
        )?;
        recipe.set_compile_time(start.elapsed());
        tracing::debug!(recipe = name, ms = recipe.compile_time().as_secs_f64() * 1e3, "recipe ready");
        Ok(recipe)
    }

    /// Everything that determines the compiled recipe, as text.
    fn signature(&self) -> Vec<u8> {
        let mut s = String::new();
        for t in &self.tensors {
            let _ = writeln!(s, "T {} {:?} {:?} external={}", t.name, t.dtype, t.shape, t.external);
        }
        for (alias, of) in &self.aliases {
            let _ = writeln!(s, "A {} {}", alias.0, of.0);
        }
        for n in &self.nodes {
            let ids = |v: &[TensorId]| v.iter().map(|id| id.0.to_string()).collect::<Vec<_>>().join(",");
            let params: String = n.params.iter().map(|b| format!("{b:02x}")).collect();
            let _ = writeln!(s, "N {} in={} out={} params={params}", n.guid, ids(&n.inputs), ids(&n.outputs));
        }
        s.into_bytes()
    }

    fn build(&self, name: &str) -> Result<sys::synRecipeHandle> {
        let graph = GraphHandle::new()?;
        // Declared after `graph`, so they are destroyed before it.
        let mut sections = Vec::new();
        // Section of each external tensor, by tensor index.
        let mut section_of: Vec<Option<usize>> = vec![None; self.tensors.len()];
        let mut handles = Vec::with_capacity(self.tensors.len());
        for (i, t) in self.tensors.iter().enumerate() {
            let cname = CString::new(t.name.as_str()).expect("checked in Graph::tensor");
            let mut tensor = std::ptr::null_mut();
            let geometry = sys::synTensorGeometry { sizes: t.synapse_sizes(), dims: t.shape.len() as u32 };
            // SAFETY: valid graph handle, out-pointer and NUL-terminated name; the tensor belongs to the graph.
            unsafe {
                check(
                    sys::synTensorHandleCreate(&mut tensor, graph.0, sys::synTensorType::DATA_TENSOR, cname.as_ptr()),
                    "synTensorHandleCreate",
                )?;
                check(
                    sys::synTensorSetGeometry(tensor, &geometry, sys::synGeometryType::synGeometrySizes),
                    "synTensorSetGeometry",
                )?;
                check(sys::synTensorSetDeviceDataType(tensor, t.dtype.to_synapse()), "synTensorSetDeviceDataType")?;
            }
            if t.external {
                let base = self.aliases.iter().find(|(alias, _)| alias.0 == i).map(|(_, of)| of.0);
                let index = match base.and_then(|b| section_of[b]) {
                    Some(index) => index,
                    None => {
                        let section = SectionHandle::new(&graph)?;
                        // SAFETY: the section belongs to `graph`.
                        check(unsafe { sys::synSectionSetPersistent(section.0, true) }, "synSectionSetPersistent")?;
                        sections.push(section);
                        sections.len() - 1
                    }
                };
                section_of[i] = Some(index);
                // SAFETY: the section and tensor both belong to `graph`.
                let status = unsafe { sys::synTensorAssignToSection(tensor, sections[index].0, 0) };
                check(status, "synTensorAssignToSection")?;
            }
            handles.push(tensor);
        }
        for (k, node) in self.nodes.iter().enumerate() {
            let inputs: Vec<sys::synTensor> = node.inputs.iter().map(|id| handles[id.0]).collect();
            let outputs: Vec<sys::synTensor> = node.outputs.iter().map(|id| handles[id.0]).collect();
            let guid = CString::new(node.guid.as_str()).expect("checked in Graph::node");
            // `<guid>_<index>.<first output>`: unique, and names the node's output in profiler traces.
            let output = node.outputs.first().map_or("", |id| self.tensors[id.0].name.as_str());
            let node_name = CString::new(format!("{}_{k}.{output}", node.guid)).expect("no NUL");
            let params = if node.params.is_empty() { std::ptr::null() } else { node.params.as_ptr().cast() };
            // SAFETY: every handle belongs to `graph`; the arrays, params and strings outlive the call.
            let status = unsafe {
                sys::synNodeCreate(
                    graph.0,
                    inputs.as_ptr(),
                    outputs.as_ptr(),
                    inputs.len() as u32,
                    outputs.len() as u32,
                    params,
                    node.params.len() as u32,
                    guid.as_ptr(),
                    node_name.as_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            check_with(status, || format!("synNodeCreate {} (node {k})", node.guid).into())?;
        }
        let cname = CString::new(name).expect("checked in compile");
        let mut recipe = std::ptr::null_mut();
        // SAFETY: valid graph and out-pointer; a null build log path is allowed.
        let status = unsafe { sys::synGraphCompile(&mut recipe, graph.0, cname.as_ptr(), std::ptr::null()) };
        check_with(status, || format!("synGraphCompile {name}").into())?;
        drop(sections);
        Ok(recipe)
    }
}

fn gemm_params(transpose_a: bool, transpose_b: bool) -> [u8; 2] {
    // `synGEMMParams` is two C++ bools.
    [transpose_a as u8, transpose_b as u8]
}

pub(crate) fn invalid(message: String) -> Error {
    Error::Invalid(message)
}

struct GraphHandle(sys::synGraphHandle);

impl GraphHandle {
    fn new() -> Result<GraphHandle> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { sys::synGraphCreate(&mut graph, sys::synDeviceType::synDeviceGaudi2) }, "synGraphCreate")?;
        Ok(GraphHandle(graph))
    }
}

impl Drop for GraphHandle {
    fn drop(&mut self) {
        // SAFETY: destroyed exactly once; a compiled recipe does not depend on its graph.
        log_failure(unsafe { sys::synGraphDestroy(self.0) }, "synGraphDestroy");
    }
}

struct SectionHandle(sys::synSectionHandle);

impl SectionHandle {
    fn new(graph: &GraphHandle) -> Result<SectionHandle> {
        let mut section = std::ptr::null_mut();
        // SAFETY: valid graph and out-pointer.
        check(unsafe { sys::synSectionCreate(&mut section, 0, graph.0) }, "synSectionCreate")?;
        Ok(SectionHandle(section))
    }
}

impl Drop for SectionHandle {
    fn drop(&mut self) {
        // SAFETY: destroyed exactly once, before its graph.
        log_failure(unsafe { sys::synSectionDestroy(self.0) }, "synSectionDestroy");
    }
}
