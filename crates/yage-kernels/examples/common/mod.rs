//! Shared by the `yage-kernels` device examples: a PRNG, running a recipe on host data, BF16 comparison, model shapes.
#![allow(dead_code)]

pub mod model;

use std::fmt;

use half::bf16;
use hpu::{Recipe, Stream};

/// Deterministic xorshift64 PRNG.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn normal(&mut self) -> f32 {
        let (a, b) = (self.uniform().max(1e-7), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }

    pub fn bf16s(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        (0..n).map(|_| bf16::from_f32(self.normal() * scale)).collect()
    }

    pub fn uniform_bf16s(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        (0..n).map(|_| bf16::from_f32((self.uniform() * 2.0 - 1.0) * scale)).collect()
    }
}

pub fn bytes<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

/// A recipe's external tensors after a launch, by name.
pub struct Outputs<'r> {
    recipe: &'r Recipe,
    data: Vec<Vec<u8>>,
}

impl Outputs<'_> {
    pub fn bytes(&self, name: &str) -> &[u8] {
        &self.data[self.recipe.index(name).expect("external tensor")]
    }

    pub fn get<T: bytemuck::Pod>(&self, name: &str) -> &[T] {
        bytemuck::cast_slice(self.bytes(name))
    }
}

/// Runs `recipe` once with [`Recipe::run_on_host`]: `inputs` by name, every other tensor starts as zeros.
pub fn run<'r>(recipe: &'r Recipe, stream: &Stream, inputs: &[(&str, &[u8])]) -> hpu::Result<Outputs<'r>> {
    Ok(Outputs { recipe, data: recipe.run_on_host(stream, inputs)? })
}

/// BF16 ULP distance between two finite values (+0 and -0 are 0 apart).
pub fn ulps(a: bf16, b: bf16) -> u16 {
    if (a.to_bits() ^ b.to_bits()) & 0x8000 != 0 {
        (a.to_bits() & 0x7fff) + (b.to_bits() & 0x7fff)
    } else {
        a.to_bits().abs_diff(b.to_bits())
    }
}

/// ULP distances of a result from its reference.
#[derive(Clone, Copy, Default)]
pub struct Diff {
    pub equal: usize,
    pub one: usize,
    pub more: usize,
    pub worst: u16,
}

impl Diff {
    pub fn of(got: &[bf16], want: &[bf16]) -> Diff {
        let mut diff = Diff::default();
        for (a, b) in got.iter().zip(want) {
            let d = ulps(*a, *b);
            match d {
                0 => diff.equal += 1,
                1 => diff.one += 1,
                _ => diff.more += 1,
            }
            diff.worst = diff.worst.max(d);
        }
        diff
    }

    pub fn differing(&self) -> usize {
        self.one + self.more
    }
}

impl std::ops::AddAssign for Diff {
    fn add_assign(&mut self, other: Diff) {
        self.equal += other.equal;
        self.one += other.one;
        self.more += other.more;
        self.worst = self.worst.max(other.worst);
    }
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} equal, {} at 1 ulp, {} more (max {})", self.equal, self.one, self.more, self.worst)
    }
}

/// Returns `(values differing, worst ULP distance)`.
pub fn compare(got: &[bf16], want: &[bf16]) -> (usize, u16) {
    let diff = Diff::of(got, want);
    (diff.differing(), diff.worst)
}

/// Prints the [`Diff`] of `got` from `want` and returns it.
pub fn report(name: &str, got: &[bf16], want: &[bf16]) -> Diff {
    let diff = Diff::of(got, want);
    println!("{name}: {diff}");
    diff
}
