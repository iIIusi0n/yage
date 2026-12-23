//! Device test of the wide-residual step, every variant, against the CPU reference. Written streams must match bit
//! for bit; normed outputs may differ by one BF16 ulp where the fp32 sum of squares is added in another order.
//! Run on the Gaudi host: `cargo run --release -p yage-kernels --example wide [tokens...]`.
mod common;

use std::error::Error;

use common::{Rng, bytes, compare};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::wide::{self, Read, Write, WriteLogits};

const HIDDEN: usize = 3072;
const EPS: [f32; 2] = [1e-5, 1e-6];

fn logits(rng: &mut Rng, center: f32) -> [f32; 3] {
    [0, 1, 2].map(|_| center + rng.normal())
}

fn bits_differ(got: &[bf16], want: &[bf16]) -> usize {
    got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let token_counts: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let token_counts = if token_counts.is_empty() { vec![1, 5, 200] } else { token_counts };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut failed = false;

    for tokens in token_counts {
        for (write, extra, reads) in
            [(false, false, 1), (false, false, 2), (true, false, 1), (true, false, 2), (true, true, 1), (true, true, 2)]
        {
            let variant = Variant { tokens, write, extra, reads };
            failed |= variant.check(&device, &stream, &mut rng)?;
        }
    }
    if failed {
        return Err("mismatch beyond tolerance".into());
    }
    Ok(())
}

/// One kernel of the step: with or without the write (and its extra term), and one or two normed reads.
struct Variant {
    tokens: usize,
    write: bool,
    extra: bool,
    reads: usize,
}

impl Variant {
    fn check(&self, device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
        let Variant { tokens, write, extra, reads } = *self;
        let streams = rng.bf16s(tokens * 3 * HIDDEN, 2.0);
        let update = rng.bf16s(tokens * HIDDEN, 0.7);
        let extra_v = rng.bf16s(tokens * HIDDEN, 0.7);
        let norms = [rng.bf16s(HIDDEN, 0.2), rng.bf16s(HIDDEN, 0.2)]
            .map(|n| -> Vec<bf16> { n.iter().map(|v| bf16::from_f32(1.0 + v.to_f32())).collect() });
        let write_logits = WriteLogits { write: logits(rng, -4.0), retention: logits(rng, 6.0) };
        let (read, read2) = (logits(rng, 0.0), logits(rng, 0.0));
        let coeffs = wide::coefficients(write.then_some(&write_logits), &read, (reads == 2).then_some(&read2));

        let (t, h) = (tokens as u64, HIDDEN as u64);
        let mut g = Graph::new(device);
        let s_id = g.external("streams", DType::BF16, &[t, 3, h])?;
        let w = if write {
            let update = g.external("update", DType::BF16, &[t, h])?;
            let extra = if extra { Some(g.external("extra", DType::BF16, &[t, h])?) } else { None };
            let new_streams = g.external("new_streams", DType::BF16, &[t, 3, h])?;
            Some(Write { update, extra, new_streams })
        } else {
            None
        };
        let c_id = g.external("coeffs", DType::F32, &[wide::COEFFS as u64])?;
        let mut read_ids = Vec::new();
        for (r, &eps) in EPS.iter().enumerate().take(reads) {
            let norm = g.external(&format!("norm{r}"), DType::BF16, &[h])?;
            let out = g.external(&format!("out{r}"), DType::BF16, &[t, h])?;
            read_ids.push(Read { norm, eps, out });
        }
        wide::step(&mut g, s_id, c_id, w, &read_ids)?;
        let name = format!("example_wide_{tokens}_{}{}{reads}", u8::from(write), u8::from(extra));
        let recipe = g.compile(&name)?;

        // The variant decides which of these tensors exist.
        let inputs = [
            ("streams", bytes(&streams)),
            ("update", bytes(&update)),
            ("extra", bytes(&extra_v)),
            ("coeffs", bytes(&coeffs)),
            ("norm0", bytes(&norms[0])),
            ("norm1", bytes(&norms[1])),
        ];
        let inputs: Vec<_> = inputs.into_iter().filter(|(name, _)| recipe.index(name).is_some()).collect();
        let out = common::run(&recipe, stream, &inputs)?;

        let write_args = write.then(|| (&update[..], extra.then_some(&extra_v[..])));
        let read_args: Vec<(&[bf16], f32)> = (0..reads).map(|r| (&norms[r][..], EPS[r])).collect();
        let (want_streams, want_outs) = wide::reference(&streams, HIDDEN, &coeffs, write_args, &read_args);
        let mut failed = false;
        let mut report = format!("T={tokens:<4} write={write:<5} extra={extra:<5} reads={reads}");
        if let Some(want) = want_streams {
            let bad = bits_differ(out.get("new_streams"), &want);
            report += &format!(" | streams: {bad} differ");
            failed |= bad != 0;
        }
        for (r, want) in want_outs.iter().enumerate() {
            let got: &[bf16] = out.get(&format!("out{r}"));
            let (_, worst) = compare(got, want);
            report += &format!(" | out{r}: {} differ (max {worst} ulp)", bits_differ(got, want));
            failed |= worst > 1;
        }
        println!("{report}");
        Ok(failed)
    }
}
