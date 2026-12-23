//! Compiles one step recipe of the whole model, without weights: for compiler experiments (run with Synapse's
//! GRAPH_VISUALIZATION=1 to dump the post-compile graph).
//! `compile_step <model dir> <tokens> <context> [tapped]`

use std::error::Error;
use std::time::Instant;

use hpu::{Device, Graph};
use nemochonk::{Config, Forward, Logits, Pool, StepShape, Taps};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, tokens, context, rest @ ..] = args.as_slice() else {
        return Err("usage: compile_step <model dir> <tokens> <context> [tapped]".into());
    };
    let cfg = Config::load(dir)?;
    let device = Device::acquire()?;
    let taps = if rest.first().is_some_and(|a| a == "tapped") { Taps::All } else { Taps::None };
    let (tokens, context): (usize, usize) = (tokens.parse()?, context.parse()?);
    let pool = Pool { slots: 1, pages: nemochonk::forward::pages(context) };
    let mut fwd = Forward::new(&cfg, Graph::new(&device), StepShape::single(tokens, context), pool, taps)?;
    fwd.model(Logits::Last)?;
    let started = Instant::now();
    let recipe = fwd.into_graph().compile(&format!("compile_step_t{tokens}_l{context}"))?;
    println!("compiled in {:.1} s; workspace {} MB", started.elapsed().as_secs_f64(), recipe.workspace_bytes() >> 20);
    Ok(())
}
