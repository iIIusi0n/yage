//! Token selection on the host, in vLLM's order (`docs/nemochonk/notes/mtp_tokenizer_api.md` C.2): penalties, then
//! temperature, min-p, top-k and top-p, then a draw. Defaults are the reference server's: temperature 1, top-p 1,
//! top-k off, min-p 0, no penalties.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    /// 0 (or negative) turns it off.
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> SamplingParams {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy(&self) -> bool {
        self.temperature < 1e-5
    }
}

/// Samples the tokens of one sequence.
#[derive(Debug)]
pub struct Sampler {
    params: SamplingParams,
    rng: SmallRng,
    /// Output token counts (frequency/presence penalties) and seen tokens (repetition penalty), by id.
    output_counts: Vec<u32>,
    seen: Vec<bool>,
}

impl Sampler {
    pub fn new(params: SamplingParams, vocab: usize, prompt: &[u32]) -> Sampler {
        let rng = match params.seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_os_rng(),
        };
        let mut seen = vec![false; vocab];
        if params.repetition_penalty != 1.0 {
            for &t in prompt {
                seen[t as usize] = true;
            }
        }
        Sampler { params, rng, output_counts: vec![0; vocab], seen }
    }

    pub fn accept(&mut self, token: u32) {
        self.output_counts[token as usize] += 1;
        self.seen[token as usize] = true;
    }

    /// Whether [`Sampler::sample`] picks the plain argmax of the logits, so the device's greedy token can stand in.
    pub fn plain_greedy(&self) -> bool {
        self.params.greedy() && !self.penalizes()
    }

    fn penalizes(&self) -> bool {
        let p = &self.params;
        p.repetition_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0
    }

    /// The next token from the logits of the last position; `allowed` masks tokens out when it returns false.
    pub fn sample(&mut self, logits: &mut [f32], allowed: impl Fn(u32) -> bool) -> u32 {
        self.sample_in(logits, allowed, &ATTEMPTS)
    }

    /// Verifies `draft`, a token proposed with certainty: `None` accepts it, with probability p(draft) under
    /// [`Sampler::sample`]'s distribution; otherwise the replacement, drawn from that distribution without the draft.
    pub fn verify(&mut self, logits: &mut [f32], draft: u32, allowed: impl Fn(u32) -> bool) -> Option<u32> {
        self.verify_in(logits, draft, allowed, &ATTEMPTS)
    }

    fn sample_in(&mut self, logits: &mut [f32], allowed: impl Fn(u32) -> bool, attempts: &[bool]) -> u32 {
        let max = self.penalize(logits, allowed);
        if self.params.greedy() {
            return argmax(logits);
        }
        let u = self.rng.random::<f64>();
        for &whole in attempts {
            let Some(mut weighted) = self.weigh(logits, max, whole) else { continue };
            match weighted.draw(u, None) {
                Pick::Token(id) => return id,
                Pick::Empty => break,
                Pick::Unsure => {}
            }
        }
        argmax(logits)
    }

    fn verify_in(
        &mut self,
        logits: &mut [f32],
        draft: u32,
        allowed: impl Fn(u32) -> bool,
        attempts: &[bool],
    ) -> Option<u32> {
        let max = self.penalize(logits, allowed);
        if self.params.greedy() {
            let id = argmax(logits);
            return (id != draft).then_some(id);
        }
        let accept = self.rng.random::<f64>();
        let mut replacement = None;
        for &whole in attempts {
            let Some(mut weighted) = self.weigh(logits, max, whole) else { continue };
            let own = match weighted.candidates.iter().find(|c| c.0 == draft) {
                Some(c) => f64::from(c.1),
                None if weighted.partial => f64::from(weight(logits[draft as usize], max, self.params.temperature)),
                None => 0.0,
            };
            if accept < own / weighted.total {
                return None;
            }
            let u = *replacement.get_or_insert_with(|| self.rng.random::<f64>());
            match weighted.draw(u, Some((draft, own))) {
                Pick::Token(id) => return Some(id),
                Pick::Empty => break,
                Pick::Unsure => {}
            }
        }
        Some(argmax(logits))
    }

    /// Applies the penalties and the mask in place and returns the largest logit.
    fn penalize(&self, logits: &mut [f32], allowed: impl Fn(u32) -> bool) -> f32 {
        let p = &self.params;
        let penalizes = self.penalizes();
        let mut max = f32::NEG_INFINITY;
        for (id, l) in logits.iter_mut().enumerate() {
            if !allowed(id as u32) {
                *l = f32::NEG_INFINITY;
                continue;
            }
            if penalizes {
                if p.repetition_penalty != 1.0 && self.seen[id] {
                    *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
                }
                let count = self.output_counts[id];
                if count > 0 {
                    *l -= p.frequency_penalty * count as f32 + p.presence_penalty;
                }
            }
            max = max.max(*l);
        }
        max
    }

    /// The weights after the filters. Unless `whole`, only tokens of at least `FLOOR` are listed, which is nearly
    /// always enough; `None` when a filter's boundary lies among the others.
    fn weigh(&self, logits: &[f32], max: f32, whole: bool) -> Option<Weighted> {
        let p = &self.params;
        let floor = if whole { 0.0 } else { FLOOR };
        let mut weighted = Weighted { candidates: Vec::new(), ordered: 0, total: 0.0, partial: false };
        for (id, &l) in logits.iter().enumerate() {
            let w = weight(l, max, p.temperature);
            weighted.total += f64::from(w);
            if w >= floor && l.is_finite() {
                weighted.candidates.push((id as u32, w));
            } else {
                weighted.partial |= l.is_finite();
            }
        }
        if p.min_p > 0.0 {
            if weighted.partial && p.min_p < FLOOR {
                return None;
            }
            weighted.candidates.retain(|&(_, w)| w >= p.min_p);
            weighted.keep(weighted.candidates.len());
        }
        if p.top_k > 0 {
            let k = p.top_k as usize;
            if k < weighted.candidates.len() {
                weighted.order(k);
                weighted.keep(k);
            } else if weighted.partial {
                return None;
            }
        }
        if p.top_p < 1.0 {
            match weighted.reach(f64::from(p.top_p) * weighted.total, true, None) {
                Some(i) => weighted.keep(i + 1),
                None if weighted.partial => return None,
                None => {}
            }
        }
        Some(weighted)
    }
}

/// The first attempt lists only the likely tokens; the second lists every token, with the same result wherever
/// the first can tell.
const ATTEMPTS: [bool; 2] = [false, true];

/// A token's weight at `temperature`, relative to the largest logit's (exp(0) = 1); 0 for a masked token.
fn weight(logit: f32, max: f32, temperature: f32) -> f32 {
    if logit.is_finite() { ((logit - max) / temperature).exp() } else { 0.0 }
}

/// The least weight, relative to the best token's, listed in the first attempt.
const FLOOR: f32 = 1e-5;

/// Candidates ordered at first, before trying a longer head.
const HEAD: usize = 256;

/// (token, weight) pairs, not normalized. Draws and top-p walk them by decreasing weight, ties by token.
struct Weighted {
    candidates: Vec<(u32, f32)>,
    /// How many of the first candidates are in that order, and ahead of the rest.
    ordered: usize,
    /// The weight of every token that passed the filters.
    total: f64,
    /// Tokens lighter than any candidate are not listed.
    partial: bool,
}

enum Pick {
    Token(u32),
    Empty,
    /// It is one of the tokens not listed.
    Unsure,
}

impl Weighted {
    fn order(&mut self, head: usize) {
        let head = head.min(self.candidates.len());
        if head <= self.ordered {
            return;
        }
        let first = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if head < self.candidates.len() {
            self.candidates.select_nth_unstable_by(head, first);
        }
        self.candidates[..head].sort_unstable_by(first);
        self.ordered = head;
    }

    /// Keeps the first `count` candidates, which are all the tokens there are from now on.
    fn keep(&mut self, count: usize) {
        self.candidates.truncate(count);
        self.ordered = self.ordered.min(count);
        self.total = self.candidates.iter().map(|c| f64::from(c.1)).sum();
        self.partial = false;
    }

    /// The first candidate, without `except`, at which the cumulative weight reaches `target` (`inclusive`) or
    /// passes it.
    fn reach(&mut self, target: f64, inclusive: bool, except: Option<u32>) -> Option<usize> {
        let mut head = HEAD;
        loop {
            self.order(head);
            let mut sum = 0.0;
            for (i, &(id, w)) in self.candidates[..self.ordered].iter().enumerate() {
                if Some(id) == except {
                    continue;
                }
                sum += f64::from(w);
                if sum > target || (inclusive && sum == target) {
                    return Some(i);
                }
            }
            if self.ordered == self.candidates.len() {
                return None;
            }
            head = self.ordered * 4;
        }
    }

    /// The token at fraction `u` of the weight, leaving `except` (a token and its weight) out.
    fn draw(&mut self, u: f64, except: Option<(u32, f64)>) -> Pick {
        let total = self.total - except.map_or(0.0, |e| e.1);
        let except = except.map(|e| e.0);
        match self.reach(u * total, false, except) {
            Some(i) => Pick::Token(self.candidates[i].0),
            None if self.partial => Pick::Unsure,
            None => match self.candidates.iter().rfind(|c| Some(c.0) != except) {
                Some(c) => Pick::Token(c.0),
                None => Pick::Empty,
            },
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().fold(0, |best, (i, &v)| if v > logits[best] { i } else { best }) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_p_matches_a_full_sort() {
        // Flat and peaked distributions over 5000 tokens: the kept head ends inside and beyond the first 256.
        for scale in [0.01f32, 1.0, 8.0] {
            let logits: Vec<f32> = (0..5000u32).map(|i| ((i * 7919) % 5000) as f32 / 5000.0 * scale).collect();
            let params = SamplingParams { top_p: 0.9, temperature: 1.0, ..Default::default() };
            let s = Sampler::new(params, logits.len(), &[]);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let kept = s.weigh(&logits, max, false).expect("decided").candidates;
            let mut all: Vec<(u32, f32)> =
                logits.iter().enumerate().map(|(i, &l)| (i as u32, (l - max).exp())).collect();
            all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let total: f64 = all.iter().map(|&(_, w)| f64::from(w)).sum();
            let mut cumulative = 0.0;
            let keep = all.iter().position(|&(_, w)| {
                cumulative += f64::from(w);
                cumulative >= 0.9 * total
            });
            assert_eq!(kept.len(), keep.unwrap() + 1, "scale {scale}");
            assert_eq!(
                kept.iter().map(|c| c.1).collect::<Vec<_>>(),
                all[..kept.len()].iter().map(|c| c.1).collect::<Vec<_>>()
            );
        }
    }

    /// Leaving the far tail out at first picks the tokens that weighing every token picks.
    #[test]
    fn the_first_attempt_is_exact() {
        let vocab = 20_000;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let variants = [
            SamplingParams { temperature: 0.7, top_p: 0.95, ..Default::default() },
            SamplingParams { temperature: 1.0, ..Default::default() },
            SamplingParams { temperature: 0.3, top_k: 40, ..Default::default() },
            SamplingParams { temperature: 1.5, min_p: 0.05, top_p: 0.9, ..Default::default() },
            SamplingParams { temperature: 0.8, repetition_penalty: 1.1, frequency_penalty: 0.2, ..Default::default() },
            SamplingParams { temperature: 0.05, top_k: 500, ..Default::default() },
        ];
        for (v, params) in variants.into_iter().enumerate() {
            let params = SamplingParams { seed: Some(3 + v as u64), ..params };
            let mut quick = Sampler::new(params.clone(), vocab, &[5, 6]);
            let mut whole = Sampler::new(params, vocab, &[5, 6]);
            for round in 0..300 {
                // Spreads from flat to peaked; a few tokens stand out.
                let spread = [1.0, 12.0, 40.0, 90.0][round % 4];
                let mut logits: Vec<f32> = (0..vocab).map(|_| uniform() * spread - spread).collect();
                for _ in 0..3 {
                    logits[(uniform() * vocab as f32) as usize % vocab] = uniform() * 4.0;
                }
                let allowed = |t: u32| t != 2;
                let (a, b) = if round % 3 == 0 {
                    let draft = (uniform() * 50.0) as u32;
                    let a = quick.verify(&mut logits.clone(), draft, allowed).unwrap_or(draft);
                    (a, whole.verify_in(&mut logits, draft, allowed, &[true]).unwrap_or(draft))
                } else {
                    (quick.sample(&mut logits.clone(), allowed), whole.sample_in(&mut logits, allowed, &[true]))
                };
                assert_eq!(a, b, "variant {v}, round {round}");
                quick.accept(a);
                whole.accept(b);
            }
        }
    }

    #[test]
    fn greedy_and_filters() {
        let mut logits = vec![0.0, 3.0, 1.0, 2.9];
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, ..Default::default() }, 4, &[]);
        assert_eq!(s.sample(&mut logits.clone(), |_| true), 1);
        assert_eq!(s.sample(&mut logits, |t| t != 1), 3);
        // top-k 1 is greedy whatever the temperature.
        let params = SamplingParams { top_k: 1, seed: Some(7), ..Default::default() };
        let mut s = Sampler::new(params, 4, &[]);
        for _ in 0..20 {
            assert_eq!(s.sample(&mut [0.0, 3.0, 1.0, 2.9], |_| true), 1);
        }
        // min-p 0.5 keeps tokens within ln 2 of the best: 1 and 3.
        let params = SamplingParams { min_p: 0.5, seed: Some(7), ..Default::default() };
        let mut s = Sampler::new(params, 4, &[]);
        for _ in 0..50 {
            assert!(matches!(s.sample(&mut [0.0, 3.0, 1.0, 2.9], |_| true), 1 | 3));
        }
    }

    /// Verifying any draft yields tokens with the sampling distribution: frequencies within 4 standard errors.
    #[test]
    fn verification_keeps_the_distribution() {
        let logits = [0.0f32, 1.0, 2.0, -1.0];
        let params = SamplingParams { temperature: 0.8, top_k: 3, seed: Some(11), ..Default::default() };
        let weights: Vec<f64> = logits.iter().map(|&l| f64::from((l - 2.0) / 0.8).exp()).collect();
        let total: f64 = weights[..3].iter().sum();
        let trials = 200_000;
        for draft in [2u32, 0, 3] {
            let mut s = Sampler::new(params.clone(), 4, &[]);
            let mut counts = [0usize; 4];
            for _ in 0..trials {
                let token = s.verify(&mut logits.clone(), draft, |_| true).unwrap_or(draft);
                counts[token as usize] += 1;
            }
            for (id, &count) in counts.iter().enumerate() {
                let p = if id < 3 { weights[id] / total } else { 0.0 };
                let error = (p * (1.0 - p) / trials as f64).sqrt();
                let got = count as f64 / trials as f64;
                assert!((got - p).abs() <= 4.0 * error + 1e-9, "draft {draft}: token {id} at {got}, want {p}");
            }
        }
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, ..Default::default() }, 4, &[]);
        assert_eq!(s.verify(&mut logits.clone(), 2, |_| true), None);
        assert_eq!(s.verify(&mut logits.clone(), 1, |_| true), Some(2));
    }
}
