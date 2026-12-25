//! Step shapes and their recipes: which shapes serving reaches, compiling and binding a recipe, launching it.

use std::collections::{HashMap, hash_map};
use std::time::Instant;

use hpu::{Binding, DeviceBuffer, Graph, PreparedLaunch, Recipe};
use nemochonk::{Forward, Logits, StepShape, Taps, Vision};

use super::{CHUNKS, CONTEXTS, Entry, Key, Kind, Model, PREFILL_CONTEXTS, Rebound};
use crate::{Error, Result};

fn contexts_for_step(sequences: usize, window: usize) -> &'static [usize] {
    if sequences == 1 && window >= CHUNKS[0] { &PREFILL_CONTEXTS } else { &CONTEXTS }
}

/// The context bucket of a step of `(sequences, window)` whose last token is at position `end - 1`.
pub fn context_for_step(sequences: usize, window: usize, end: usize) -> usize {
    *contexts_for_step(sequences, window).iter().find(|&&c| c >= end).expect("contexts up to the longest sequence")
}

/// The largest prompt step that fits the remaining tokens.
pub(super) fn chunk(rest: usize) -> usize {
    *CHUNKS.iter().find(|&&c| c <= rest).expect("chunk of 1")
}

/// The batch sizes decode steps are padded to: powers of two up to the one holding `sequences`.
pub(super) fn batch_sizes(sequences: usize) -> impl Iterator<Item = usize> {
    (0..).map(|i| 1usize << i).take_while(move |&b| b < 2 * sequences.max(1))
}

/// Shapes reachable by the scheduler. Include the enclosing bucket for nonstandard context limits.
fn serving_keys(sequences: usize, max_context: usize, depth: usize) -> Vec<Key> {
    let mut keys = Vec::new();
    let mut add = |kind, sequences, window| {
        if window <= max_context {
            let longest = context_for_step(sequences, window, max_context);
            for &context in contexts_for_step(sequences, window) {
                if window <= context && context <= longest {
                    keys.push((kind, StepShape { sequences, window, context }));
                }
            }
        }
    };
    for window in CHUNKS {
        add(Kind::Step { tapped: false }, 1, window);
    }
    for batch in batch_sizes(sequences).skip(1) {
        add(Kind::Step { tapped: false }, batch, 1);
        if depth > 0 {
            add(Kind::Mtp { draft: false }, batch, 1);
        }
    }
    if depth > 0 {
        add(Kind::Verify, 1, depth + 1);
        // The cache pass takes a prompt chunk or the accepted prefix including the target token; drafts are one row.
        let mut rows: Vec<_> = CHUNKS.into_iter().chain(1..=depth + 1).collect();
        rows.sort_unstable();
        rows.dedup();
        for window in rows.into_iter().rev() {
            add(Kind::Mtp { draft: false }, 1, window);
        }
        add(Kind::Mtp { draft: true }, 1, 1);
    }
    keys
}

/// A serving recipe of [`Model::warm_up`], reported before it is compiled and again when it is ready.
#[derive(Clone, Copy, Debug)]
pub struct Preparing {
    pub index: usize,
    pub total: usize,
    pub graph: &'static str,
    pub shape: StepShape,
    /// Elapsed preparation time in seconds.
    pub ready: Option<f64>,
}

#[derive(Debug)]
pub(super) struct Invocation {
    program: [u8; 32],
    names: Vec<String>,
    prepared: Option<PreparedLaunch>,
}

impl Model {
    /// Compiles every serving recipe.
    pub fn warm_up(&mut self, mut progress: impl FnMut(Preparing)) -> Result<()> {
        let keys = serving_keys(self.sequences(), self.max_context, self.draft_depth());
        for (index, &(kind, shape)) in keys.iter().enumerate() {
            let mut step = Preparing { index, total: keys.len(), graph: kind.name(), shape, ready: None };
            progress(step);
            let started = Instant::now();
            self.recipe((kind, shape))?;
            step.ready = Some(started.elapsed().as_secs_f64());
            progress(step);
        }
        // A larger scratch tensor clears older address tables. Rebind once sizes are final.
        for key in keys {
            self.recipe(key)?;
        }
        Ok(())
    }

    /// Disallow graph compilation once the scheduler starts accepting requests.
    pub(crate) fn finish_startup(&mut self) {
        self.serving = true;
    }

    pub fn recipe_count(&self) -> usize {
        self.vision.as_ref().map_or(0, Vision::recipe_count) + self.recipes.len() + self.sections.len()
    }

    /// Peak workspace required by compiled recipes, excluding unused capacity.
    pub fn workspace_bytes(&self) -> u64 {
        self.recipes.values().chain(self.sections.values()).map(Recipe::workspace_bytes).max().unwrap_or(0)
    }

    /// The step shape of `entries` with `window` tokens each; padding entries do not count for the context bucket.
    pub(super) fn shape(&self, entries: &[Entry], window: usize) -> StepShape {
        let end = entries.iter().filter(|e| e.seq != self.pad()).map(|e| e.position + window).max().unwrap_or(window);
        StepShape { sequences: entries.len(), window, context: context_for_step(entries.len(), window, end) }
    }

    /// The recipe for a step shape, prepared during warm-up; scratch and workspace grow to fit it.
    pub(super) fn recipe(&mut self, key: Key) -> Result<()> {
        if self.prefills.contains_key(&key) {
            return self.prepare_prefill_bindings(key);
        }
        if !self.recipes.contains_key(&key) {
            if self.serving {
                return Err(Error::Request(format!("unprepared serving shape {key:?}")));
            }
            let (kind, shape) = key;
            let taps = if kind == (Kind::Step { tapped: true }) { Taps::All } else { Taps::None };
            let mut fwd = Forward::new(&self.cfg, Graph::new(&self.device), shape, self.pool, taps)?;
            let StepShape { sequences: b, window: t, context: l } = shape;
            let name = match kind {
                Kind::Step { .. } => {
                    let logits = fwd.model(Logits::Last)?;
                    fwd.greedy(logits)?;
                    format!("{}_b{b}_t{t}_l{l}", kind.name())
                }
                Kind::Verify => {
                    fwd.verify()?;
                    format!("verify_t{t}_l{l}")
                }
                Kind::Mtp { draft } => {
                    fwd.mtp(draft)?;
                    format!("{}_b{b}_t{t}_l{l}", kind.name())
                }
            };
            let graph = fwd.into_graph();
            if t >= 64 && graph.has_sections() && !matches!(kind, Kind::Step { tapped: true }) {
                return self.prepare_prefill(key, graph, &name);
            }
            let recipe = graph.compile(&name)?;
            self.ensure_scratch(recipe.tensors().iter().map(|s| (s.name.clone(), s.bytes())))?;
            self.recipes.insert(key, recipe);
        }
        let needed = self.recipes[&key].workspace_bytes();
        if self.workspace.as_ref().map_or(0, DeviceBuffer::size) < needed {
            let name = self.recipes[&key].name().to_string();
            self.grow_workspace(needed, &name)?;
        }
        let recipe = self.recipes.get_mut(&key).expect("recipe was compiled");
        if !recipe.is_prepared() {
            let bindings: Vec<_> = recipe
                .tensors()
                .iter()
                .map(|spec| Binding::from(self.resident.get(&spec.name).unwrap_or_else(|| &self.scratch[&spec.name])))
                .collect();
            recipe.prepare(&bindings)?;
        }
        Ok(())
    }

    fn prepare_prefill(&mut self, key: Key, graph: Graph, name: &str) -> Result<()> {
        let mut plan = Vec::new();
        let mut tensors = HashMap::<String, u64>::new();
        let mut workspace = 0;
        for section in graph.sections()? {
            let program = section.signature;
            let recipe = match self.sections.entry(program) {
                hash_map::Entry::Occupied(e) => e.into_mut(),
                hash_map::Entry::Vacant(e) => {
                    let name = format!("section_{:016x}", u64::from_le_bytes(program[..8].try_into().unwrap()));
                    let r = section.graph.compile(&name)?;
                    e.insert(r)
                }
            };
            workspace = workspace.max(recipe.workspace_bytes());
            assert_eq!(section.bindings.len(), recipe.tensors().len());
            for (binding, spec) in section.bindings.iter().zip(recipe.tensors()) {
                let bytes = tensors.entry(binding.clone()).or_default();
                *bytes = (*bytes).max(spec.bytes());
            }
            plan.push(Invocation { program, names: section.bindings, prepared: None });
        }
        self.ensure_scratch(tensors)?;
        self.grow_workspace(workspace, name)?;
        self.prefills.insert(key, plan);
        self.prepare_prefill_bindings(key)
    }

    fn prepare_prefill_bindings(&mut self, key: Key) -> Result<()> {
        let Some(plan) = self.prefills.get_mut(&key) else {
            return Ok(());
        };
        for call in plan {
            if call.prepared.is_some() {
                continue;
            }
            let buffers: Vec<_> = call
                .names
                .iter()
                .map(|n| Binding::from(self.resident.get(n).unwrap_or_else(|| &self.scratch[n])))
                .collect();
            call.prepared = Some(self.sections[&call.program].prepare_launch(&buffers)?);
        }
        Ok(())
    }

    fn ensure_scratch(&mut self, tensors: impl IntoIterator<Item = (String, u64)>) -> Result<()> {
        for (name, bytes) in tensors {
            if self.resident.get(&name).is_some() {
                continue;
            }
            let have = self.scratch.get(&name).map_or(0, DeviceBuffer::size);
            if have < bytes {
                if have != 0 {
                    self.stream.synchronize()?;
                    for old in self.recipes.values_mut() {
                        old.clear_bindings();
                    }
                    for plan in self.prefills.values_mut() {
                        for call in plan {
                            call.prepared = None;
                        }
                    }
                }
                self.scratch.insert(name, DeviceBuffer::new(&self.device, bytes)?);
            }
        }
        Ok(())
    }

    pub(super) fn grow_workspace(&mut self, bytes: u64, what: &str) -> Result<()> {
        let old = self.workspace.as_ref().map_or(0, DeviceBuffer::size);
        if old >= bytes {
            return Ok(());
        }
        // Avoid holding both workspaces while growing to the 8192-token recipe.
        let available = self.device.info()?.free_bytes + old;
        if bytes > available {
            return Err(Error::Request(format!("{what} needs {bytes} workspace bytes, {available} available")));
        }
        if old != 0 {
            self.stream.synchronize()?;
        }
        self.workspace = None;
        self.workspace = Some(DeviceBuffer::new(&self.device, bytes)?);
        Ok(())
    }

    pub(super) fn launch(&self, key: Key, rebound: &Rebound<'_>) -> Result<()> {
        if let Some(plan) = self.prefills.get(&key) {
            for call in plan {
                let recipe = &self.sections[&call.program];
                let prepared = call.prepared.as_ref().expect("prefill section was prepared");
                let overrides = rebound.iter().flat_map(|&(tensor, buffer, offset)| {
                    call.names
                        .iter()
                        .enumerate()
                        .filter(move |(_, n)| n.as_str() == tensor)
                        .map(move |(i, _)| (i, Binding::new(&self.scratch[buffer], offset)))
                });
                recipe.launch_with(&self.stream, self.workspace.as_ref(), prepared, overrides)?;
            }
            return Ok(());
        }
        let recipe = &self.recipes[&key];
        let overrides =
            rebound.iter().map(|&(name, buffer, offset)| (name, Binding::new(&self.scratch[buffer], offset)));
        recipe.launch_prepared(&self.stream, self.workspace.as_ref(), overrides)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use nemochonk::forward::MAX_STEP_SEQUENCES;

    use super::*;
    use crate::DEFAULT_MAX_CONTEXT;

    #[test]
    fn warm_up_covers_long_context_tails_batches_and_accepted_prefixes() {
        let keys = serving_keys(17, DEFAULT_MAX_CONTEXT, 2);
        let unique: std::collections::HashSet<_> = keys.iter().copied().collect();
        assert_eq!(unique.len(), keys.len());
        for context in CONTEXTS {
            let single = |window| StepShape::single(window, context);
            for window in CHUNKS.into_iter().filter(|&w| w <= context) {
                assert!(unique.contains(&(Kind::Step { tapped: false }, single(window))));
            }
            for window in CHUNKS.into_iter().chain(1..=3).filter(|&w| w <= context) {
                assert!(unique.contains(&(Kind::Mtp { draft: false }, single(window))));
            }
            assert!(unique.contains(&(Kind::Mtp { draft: true }, single(1))));
            assert!(unique.contains(&(Kind::Verify, single(3))));
            for sequences in [1, 2, 4, 8, 16, 32] {
                let shape = StepShape { sequences, window: 1, context };
                assert!(unique.contains(&(Kind::Step { tapped: false }, shape)));
                assert!(unique.contains(&(Kind::Mtp { draft: false }, shape)));
            }
        }
    }

    #[test]
    fn warm_up_respects_configuration() {
        let keys = serving_keys(1, 5000, 0);
        assert!(keys.iter().all(|&(k, s)| k == Kind::Step { tapped: false }
            && s.sequences == 1
            && s.window <= 5000
            && s.window <= s.context
            && s.context <= 8192));
        assert!(keys.contains(&(Kind::Step { tapped: false }, StepShape::single(4096, 8192))));
        assert!(serving_keys(1, 16385, 3).contains(&(Kind::Verify, StepShape::single(4, 65536))));
    }

    #[test]
    fn warm_up_stops_at_the_enclosing_bucket_for_each_window() {
        let keys = serving_keys(1, 262145, 2);
        let full = CHUNKS[0];
        assert_eq!(context_for_step(1, full, 262145), 327680);
        assert_eq!(context_for_step(1, 3, 65539), 131072);
        assert_eq!(context_for_step(1, 3, 262145), 1048576);
        for &c in &PREFILL_CONTEXTS {
            let step = (Kind::Step { tapped: false }, StepShape::single(full, c));
            assert_eq!(keys.contains(&step), c <= 327680);
        }
        assert!(keys.contains(&(Kind::Verify, StepShape::single(3, 1048576))));
    }

    #[test]
    fn prompt_pieces_take_the_largest_step_that_fits() {
        for n in [1, 7, 8, 63, 64, 65, 511, 512, 1024, 2048, 4096, 8192, 8201, 16384, 32256, 1 << 20] {
            let mut rest = n;
            while rest > 0 {
                let size = chunk(rest);
                assert!(size <= rest && CHUNKS.contains(&size));
                assert!(CHUNKS.iter().all(|&c| c <= size || c > rest));
                rest -= size;
            }
        }
        assert_eq!(context_for_step(1, 8192, 8192), 8192);
    }

    #[test]
    fn padded_batch_always_fits_sequence_inputs() {
        for n in 1..=MAX_STEP_SEQUENCES {
            let b = batch_sizes(n).last().unwrap();
            assert_eq!(b, n.next_power_of_two());
            assert!(b <= MAX_STEP_SEQUENCES);
        }
    }
}
