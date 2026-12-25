//! Token selection on the host, in vLLM's order (`docs/nemochonk/notes/mtp_tokenizer_api.md` C.2): penalties, then
//! temperature, min-p, top-k and top-p, then a draw. Defaults are the reference server's: temperature 1, top-p 1,
//! top-k off, min-p 0, no penalties.

use nemochonk::forward::{SAMPLE_K_MAX, SAMPLE_ROW_WORDS};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// Zero-copy view of one row of the device's `final.sample` buffer (`[R, SAMPLE_ROW_WORDS]`).
#[derive(Clone, Copy, Debug)]
pub struct FilteredRow<'a> {
    pub greedy_id: u32,
    pub max_logit: f32,
    pub tail_sum: f32,
    pub candidates: Option<(&'a [u32], &'a [f32])>,
}

impl<'a> FilteredRow<'a> {
    pub fn from_words(words: &'a [u32]) -> FilteredRow<'a> {
        debug_assert!(words.len() >= SAMPLE_ROW_WORDS);
        let greedy_id = words[0];
        let max_logit = f32::from_bits(words[1]);
        let tail_sum = f32::from_bits(words[2]);
        let count = words[3] as i32;
        let candidates = (count >= 0 && (count as usize) <= SAMPLE_K_MAX).then(|| {
            let n = count as usize;
            (&words[4..4 + n], bytemuck::cast_slice(&words[1028..1028 + n]))
        });
        FilteredRow { greedy_id, max_logit, tail_sum, candidates }
    }
}

/// Outcome of verifying a draft token from an on-device filtered row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyPick {
    Accept,
    Replace(u32),
    Fallback,
}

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
    output_ids: Vec<u32>,
    seen: Vec<bool>,
    seen_ids: Vec<u32>,
}

impl Sampler {
    pub fn new(params: SamplingParams, vocab: usize, prompt: &[u32]) -> Sampler {
        let rng = match params.seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_os_rng(),
        };
        let track_seen = params.repetition_penalty != 1.0;
        let track_counts = params.frequency_penalty != 0.0 || params.presence_penalty != 0.0;
        let mut seen = if track_seen { vec![false; vocab] } else { Vec::new() };
        let mut seen_ids = Vec::new();
        if track_seen {
            for &t in prompt {
                let idx = t as usize;
                if !seen[idx] {
                    seen[idx] = true;
                    seen_ids.push(t);
                }
            }
        }
        let output_counts = if track_counts { vec![0; vocab] } else { Vec::new() };
        Sampler { params, rng, output_counts, output_ids: Vec::new(), seen, seen_ids }
    }

    pub fn accept(&mut self, token: u32) {
        let idx = token as usize;
        if !self.output_counts.is_empty() {
            if self.output_counts[idx] == 0 {
                self.output_ids.push(token);
            }
            self.output_counts[idx] += 1;
        }
        if !self.seen.is_empty() && !self.seen[idx] {
            self.seen[idx] = true;
            self.seen_ids.push(token);
        }
    }

    /// Whether [`Sampler::sample`] picks the plain argmax of the logits, so the device's greedy token can stand in.
    pub fn plain_greedy(&self) -> bool {
        self.params.greedy() && !self.penalizes()
    }

    fn penalizes(&self) -> bool {
        let p = &self.params;
        p.repetition_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0
    }

    /// Runtime `sample.params` row (`[inv_temp_log2, floor_delta, masked_id_bits, 0]`) for on-device candidate
    /// filtering, or `None` when greedy or penalties require the full-logits host path.
    pub fn device_filter_params(&self, masked_id: Option<u32>) -> Option<[f32; 4]> {
        if self.params.greedy() || self.penalizes() || self.params.min_p > 1.0 {
            return None;
        }
        let inv_t_log2 = std::f32::consts::LOG2_E / self.params.temperature;
        let threshold = if self.params.min_p > 0.0 { self.params.min_p } else { FLOOR };
        let floor_delta = (-self.params.temperature * (threshold.ln() - 1e-3)).max(0.0);
        let masked = masked_id.map_or(-1i32, |id| id as i32);
        Some([inv_t_log2, floor_delta, f32::from_bits(masked as u32), 0.0])
    }

    /// Samples directly from an on-device filtered row, returning `None` if the host must fall back to full logits
    /// (overflow > 1024 candidates, masked argmax, or a rare tail draw).
    pub fn sample_filtered(&mut self, row: FilteredRow<'_>, masked_id: Option<u32>) -> Option<u32> {
        let mut weighted = self.weigh_filtered(row, masked_id)?;
        let u = self.rng.random::<f64>();
        match weighted.draw(u, None) {
            Pick::Token(id) => Some(id),
            Pick::Empty => Some(row.greedy_id),
            Pick::Unsure => None,
        }
    }

    /// Verifies `draft` directly from an on-device filtered row: `Accept` accepts the draft, `Replace(id)` rejects
    /// with replacement `id`, and `Fallback` asks the caller to fall back to full logits.
    pub fn verify_filtered(&mut self, row: FilteredRow<'_>, draft: u32, masked_id: Option<u32>) -> VerifyPick {
        let Some(mut weighted) = self.weigh_filtered(row, masked_id) else {
            return VerifyPick::Fallback;
        };
        let accept = self.rng.random::<f64>();
        let draw_replacement =
            |w: &mut Weighted, rng: &mut SmallRng, own: f64| match w.draw(rng.random(), Some((draft, own))) {
                Pick::Token(id) => VerifyPick::Replace(id),
                Pick::Empty => VerifyPick::Replace(row.greedy_id),
                Pick::Unsure => VerifyPick::Fallback,
            };
        match weighted.candidates.iter().find(|c| c.0 == draft) {
            Some(&(_, w)) => {
                let own = f64::from(w);
                if accept < own / weighted.total {
                    VerifyPick::Accept
                } else {
                    draw_replacement(&mut weighted, &mut self.rng, own)
                }
            }
            None if !weighted.partial => draw_replacement(&mut weighted, &mut self.rng, 0.0),
            None => {
                // `draft` is in the < FLOOR tail: if `accept` could possibly accept it, fall back to full logits.
                if accept < f64::from(FLOOR) / weighted.total {
                    return VerifyPick::Fallback;
                }
                let u = self.rng.random::<f64>();
                let lo = weighted.reach(u * (weighted.total - f64::from(FLOOR)).max(0.0), false, Some(draft));
                let hi = weighted.reach(u * weighted.total, false, Some(draft));
                match (lo, hi) {
                    (Some(i), Some(j)) if i == j => VerifyPick::Replace(weighted.candidates[i].0),
                    _ => VerifyPick::Fallback,
                }
            }
        }
    }

    fn weigh_filtered(&self, row: FilteredRow<'_>, masked_id: Option<u32>) -> Option<Weighted> {
        let p = &self.params;
        if p.greedy() || self.penalizes() || masked_id == Some(row.greedy_id) {
            return None;
        }
        let (ids, logits) = row.candidates?;
        let max = row.max_logit;
        if !max.is_finite() || !row.tail_sum.is_finite() {
            return None;
        }
        let mut weighted =
            Weighted { candidates: Vec::with_capacity(ids.len()), ordered: 0, total: 0.0, partial: false };
        if p.min_p > 0.0 {
            if p.min_p > 1.0 {
                return Some(weighted);
            }
            for (&id, &l) in ids.iter().zip(logits) {
                if Some(id) != masked_id && l.is_finite() {
                    let w = weight(l, max, p.temperature);
                    if w >= p.min_p {
                        weighted.candidates.push((id, w));
                    }
                }
            }
            weighted.keep(weighted.candidates.len());
            return self.filter_top_k_p(weighted);
        }
        if p.top_k > 0 {
            let k = p.top_k as usize;
            for (&id, &l) in ids.iter().zip(logits) {
                if Some(id) != masked_id && l.is_finite() {
                    let w = weight(l, max, p.temperature);
                    if w >= FLOOR {
                        weighted.candidates.push((id, w));
                    }
                }
            }
            weighted.partial = true;
            if k < weighted.candidates.len() {
                weighted.order(k);
                weighted.keep(k);
            } else if k == weighted.candidates.len() {
                weighted.keep(k);
            } else {
                return None;
            }
            return self.filter_top_p(weighted);
        }
        for (&id, &l) in ids.iter().zip(logits) {
            if Some(id) != masked_id && l.is_finite() {
                let w = weight(l, max, p.temperature);
                weighted.total += f64::from(w);
                if w >= FLOOR {
                    weighted.candidates.push((id, w));
                }
            }
        }
        weighted.total += f64::from(row.tail_sum);
        weighted.partial = true;
        self.filter_top_k_p(weighted)
    }

    /// The next token from the logits of the last position; `allowed` masks tokens out when it returns false.
    pub fn sample(&mut self, logits: &mut [f32], allowed: impl Fn(u32) -> bool) -> u32 {
        self.sample_in(logits, allowed, &ATTEMPTS)
    }

    /// As [`Sampler::sample`], masking at most a single `masked_id` in O(1) and using AVX2 for the row max.
    pub fn sample_masked(&mut self, logits: &mut [f32], masked_id: Option<u32>) -> u32 {
        let max = self.penalize_masked(logits, masked_id);
        self.sample_from_max(logits, max, &ATTEMPTS)
    }

    /// As [`Sampler::verify`], masking at most a single `masked_id` in O(1) and using AVX2 for the row max.
    pub fn verify_masked(&mut self, logits: &mut [f32], draft: u32, masked_id: Option<u32>) -> Option<u32> {
        let max = self.penalize_masked(logits, masked_id);
        self.verify_from_max(logits, max, draft, &ATTEMPTS)
    }

    /// Verifies `draft`, a token proposed with certainty: `None` accepts it, with probability p(draft) under
    /// [`Sampler::sample`]'s distribution; otherwise the replacement, drawn from that distribution without the draft.
    pub fn verify(&mut self, logits: &mut [f32], draft: u32, allowed: impl Fn(u32) -> bool) -> Option<u32> {
        self.verify_in(logits, draft, allowed, &ATTEMPTS)
    }

    fn sample_in(&mut self, logits: &mut [f32], allowed: impl Fn(u32) -> bool, attempts: &[bool]) -> u32 {
        let max = self.penalize(logits, allowed);
        self.sample_from_max(logits, max, attempts)
    }

    fn verify_in(
        &mut self,
        logits: &mut [f32],
        draft: u32,
        allowed: impl Fn(u32) -> bool,
        attempts: &[bool],
    ) -> Option<u32> {
        let max = self.penalize(logits, allowed);
        self.verify_from_max(logits, max, draft, attempts)
    }

    fn sample_from_max(&mut self, logits: &[f32], max: f32, attempts: &[bool]) -> u32 {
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

    fn verify_from_max(&mut self, logits: &[f32], max: f32, draft: u32, attempts: &[bool]) -> Option<u32> {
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

    /// Applies penalties and optional single-token mask in O(1), then finds max with AVX2.
    fn penalize_masked(&self, logits: &mut [f32], masked_id: Option<u32>) -> f32 {
        self.apply_penalties(logits);
        if let Some(id) = masked_id
            && let Some(slot) = logits.get_mut(id as usize)
        {
            *slot = f32::NEG_INFINITY;
        }
        max_f32(logits)
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let p = &self.params;
        if p.repetition_penalty != 1.0 {
            let rp = p.repetition_penalty;
            for &id in &self.seen_ids {
                let l = &mut logits[id as usize];
                *l = if *l > 0.0 { *l / rp } else { *l * rp };
            }
        }
        if !self.output_ids.is_empty() {
            let fp = p.frequency_penalty;
            let pp = p.presence_penalty;
            for &id in &self.output_ids {
                let idx = id as usize;
                logits[idx] -= fp * self.output_counts[idx] as f32 + pp;
            }
        }
    }

    /// Applies the penalties and the mask in place and returns the largest logit.
    fn penalize(&self, logits: &mut [f32], allowed: impl Fn(u32) -> bool) -> f32 {
        self.apply_penalties(logits);
        let mut max = f32::NEG_INFINITY;
        for (id, l) in logits.iter_mut().enumerate() {
            if !allowed(id as u32) {
                *l = f32::NEG_INFINITY;
            } else {
                max = max.max(*l);
            }
        }
        max
    }

    /// The weights after the filters. Unless `whole`, only tokens of at least `FLOOR` are listed, which is nearly
    /// always enough; `None` when a filter's boundary lies among the others.
    fn weigh(&self, logits: &[f32], max: f32, whole: bool) -> Option<Weighted> {
        let p = &self.params;
        let mut weighted = Weighted { candidates: Vec::new(), ordered: 0, total: 0.0, partial: false };
        if !max.is_finite() {
            return Some(weighted);
        }
        // `min_p` discards all tokens below `min_p` and recomputes `total` over the survivors, so only logits near
        // or above `max + T * ln(min_p)` need `exp()`.
        if p.min_p > 0.0 {
            if p.min_p <= 1.0 {
                let min_p_logit = max + p.temperature * (p.min_p.ln() - 1e-3);
                if min_p_logit.is_finite() {
                    for (id, &l) in logits.iter().enumerate() {
                        if l >= min_p_logit && l.is_finite() {
                            let w = weight(l, max, p.temperature);
                            if w >= p.min_p {
                                weighted.candidates.push((id as u32, w));
                            }
                        }
                    }
                    weighted.keep(weighted.candidates.len());
                    return self.filter_top_k_p(weighted);
                }
            } else {
                return Some(weighted);
            }
        }
        // When `top_k > 0` (and `min_p` is off), `keep(k)` recomputes `total` over the top `k` tokens alone; on the
        // first attempt only tokens above `FLOOR` need `exp()`.
        let floor_logit = max + p.temperature * (FLOOR.ln() - 1e-3);
        if !whole && p.top_k > 0 {
            let k = p.top_k as usize;
            for (id, &l) in logits.iter().enumerate() {
                if l >= floor_logit && l.is_finite() {
                    let w = weight(l, max, p.temperature);
                    if w >= FLOOR {
                        weighted.candidates.push((id as u32, w));
                    } else {
                        weighted.partial = true;
                    }
                } else if !weighted.partial && l.is_finite() {
                    weighted.partial = true;
                }
            }
            if k < weighted.candidates.len() {
                weighted.order(k);
                weighted.keep(k);
            } else if k == weighted.candidates.len() {
                weighted.keep(k);
            } else if weighted.partial {
                return None;
            } else {
                weighted.keep(weighted.candidates.len());
            }
            return self.filter_top_p(weighted);
        }
        if !whole {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: runtime check confirmed AVX2 and FMA support.
                unsafe {
                    weigh_general_avx2(logits, max, p.temperature, floor_logit, &mut weighted);
                }
            } else {
                weigh_general_scalar(logits, max, p.temperature, floor_logit, &mut weighted);
            }
            #[cfg(not(target_arch = "x86_64"))]
            weigh_general_scalar(logits, max, p.temperature, floor_logit, &mut weighted);
        } else {
            let underflow = max - 105.0 * p.temperature;
            for (id, &l) in logits.iter().enumerate() {
                if !l.is_finite() {
                    continue;
                }
                let w = if l < underflow { 0.0 } else { ((l - max) / p.temperature).exp() };
                weighted.total += f64::from(w);
                weighted.candidates.push((id as u32, w));
            }
        }
        if p.min_p > 0.0 {
            if weighted.partial && p.min_p < FLOOR {
                return None;
            }
            weighted.candidates.retain(|&(_, w)| w >= p.min_p);
            weighted.keep(weighted.candidates.len());
        }
        self.filter_top_k_p(weighted)
    }

    fn filter_top_k_p(&self, mut weighted: Weighted) -> Option<Weighted> {
        if self.params.top_k > 0 {
            let k = self.params.top_k as usize;
            if k < weighted.candidates.len() {
                weighted.order(k);
                weighted.keep(k);
            } else if weighted.partial {
                return None;
            }
        }
        self.filter_top_p(weighted)
    }

    fn filter_top_p(&self, mut weighted: Weighted) -> Option<Weighted> {
        if self.params.top_p < 1.0 {
            match weighted.reach(f64::from(self.params.top_p) * weighted.total, true, None) {
                Some(i) => weighted.keep(i + 1),
                None if weighted.partial => return None,
                None => {}
            }
        }
        Some(weighted)
    }
}

fn weigh_general_scalar(logits: &[f32], max: f32, temperature: f32, floor_logit: f32, weighted: &mut Weighted) {
    let inv_t_log2 = std::f32::consts::LOG2_E / temperature;
    let zero_logit = max - 36.0 * temperature;
    let (chunks, remainder) = logits.as_chunks::<8>();
    for (ci, &chunk) in chunks.iter().enumerate() {
        if chunk.iter().any(|&l| l >= floor_logit) {
            let base = ci * 8;
            for (j, &l) in chunk.iter().enumerate() {
                let w = weight(l, max, temperature);
                weighted.total += f64::from(w);
                if w >= FLOOR && l.is_finite() {
                    weighted.candidates.push(((base + j) as u32, w));
                } else {
                    weighted.partial |= l.is_finite();
                }
            }
            continue;
        }
        if !weighted.partial {
            weighted.partial = chunk.iter().any(|&l| l.is_finite());
        }
        if chunk.iter().any(|&l| l >= zero_logit) {
            weighted.total += fast_exp_tail_x8(chunk, max, inv_t_log2);
        }
    }
    let rem_base = chunks.len() * 8;
    for (j, &l) in remainder.iter().enumerate() {
        let w = weight(l, max, temperature);
        weighted.total += f64::from(w);
        if w >= FLOOR && l.is_finite() {
            weighted.candidates.push(((rem_base + j) as u32, w));
        } else {
            weighted.partial |= l.is_finite();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weigh_general_avx2(logits: &[f32], max: f32, temperature: f32, floor_logit: f32, weighted: &mut Weighted) {
    use std::arch::x86_64::*;

    let inv_t_log2 = std::f32::consts::LOG2_E / temperature;
    let zero_logit = max - 36.0 * temperature;
    let v_max = _mm256_set1_ps(max);
    let v_floor = _mm256_set1_ps(floor_logit);
    let v_zero = _mm256_set1_ps(zero_logit);
    let v_inv_t_log2 = _mm256_set1_ps(inv_t_log2);
    let v_neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let v_neg87 = _mm256_set1_ps(-87.0);
    let v_127 = _mm256_set1_epi32(127);
    let v_one = _mm256_set1_ps(1.0);
    let v_c1 = _mm256_set1_ps(std::f32::consts::LN_2);
    let v_c2 = _mm256_set1_ps(0.240_226_5);
    let v_c3 = _mm256_set1_ps(0.055_504_11);
    let v_c4 = _mm256_set1_ps(0.009_618_129);
    let v_c5 = _mm256_set1_ps(0.001_333_355_8);

    let (chunks, remainder) = logits.as_chunks::<8>();
    let mut v_sum = _mm256_setzero_ps();
    let mut acc_count = 0u32;
    let mut lanes = [0.0f32; 8];

    for (ci, chunk) in chunks.iter().enumerate() {
        // SAFETY: `chunk` is `[f32; 8]`, valid for unaligned 256-bit load.
        let v = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(v, v_floor)) != 0 {
            let base = ci * 8;
            for (j, &l) in chunk.iter().enumerate() {
                let w = weight(l, max, temperature);
                weighted.total += f64::from(w);
                if w >= FLOOR && l.is_finite() {
                    weighted.candidates.push(((base + j) as u32, w));
                } else {
                    weighted.partial |= l.is_finite();
                }
            }
            continue;
        }
        if !weighted.partial && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, v_neg_inf)) != 0 {
            weighted.partial = true;
        }
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(v, v_zero)) == 0 {
            continue;
        }
        let y = _mm256_mul_ps(_mm256_sub_ps(v, v_max), v_inv_t_log2);
        let in_range = _mm256_cmp_ps::<_CMP_GT_OQ>(y, v_neg87);
        let yc = _mm256_and_ps(in_range, y);
        let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yc);
        let f = _mm256_sub_ps(yc, r);
        let ki = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(r), v_127));
        let scale = _mm256_castsi256_ps(ki);
        let poly = _mm256_fmadd_ps(
            _mm256_fmadd_ps(
                _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(v_c5, f, v_c4), f, v_c3), f, v_c2),
                f,
                v_c1,
            ),
            f,
            v_one,
        );
        let w = _mm256_and_ps(in_range, _mm256_mul_ps(poly, scale));
        v_sum = _mm256_add_ps(v_sum, w);
        acc_count += 1;
        if acc_count == 128 {
            // SAFETY: `lanes` is `[f32; 8]`.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v_sum) };
            weighted.total += lanes.iter().map(|&x| f64::from(x)).sum::<f64>();
            v_sum = _mm256_setzero_ps();
            acc_count = 0;
        }
    }
    if acc_count > 0 {
        // SAFETY: `lanes` is `[f32; 8]`.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v_sum) };
        weighted.total += lanes.iter().map(|&x| f64::from(x)).sum::<f64>();
    }
    let rem_base = chunks.len() * 8;
    for (j, &l) in remainder.iter().enumerate() {
        let w = weight(l, max, temperature);
        weighted.total += f64::from(w);
        if w >= FLOOR && l.is_finite() {
            weighted.candidates.push(((rem_base + j) as u32, w));
        } else {
            weighted.partial |= l.is_finite();
        }
    }
}

/// Vectorizable degree-7 polynomial `sum exp((chunk[i] - max) / temperature)` for 8 far-tail logits (`w < FLOOR`).
/// Lanes with `(l - max) / temperature * LOG2_E <= -87.0` (including `-inf` and `NaN`) contribute `0.0`.
#[inline]
fn fast_exp_tail_x8(chunk: [f32; 8], max: f32, inv_t_log2: f32) -> f64 {
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    const MAGIC_BITS: i32 = 0x4b40_0000;
    const C1: f32 = std::f32::consts::LN_2;
    const C2: f32 = 0.240_226_5;
    const C3: f32 = 0.055_504_11;
    const C4: f32 = 0.009_618_129;
    const C5: f32 = 0.001_333_355_8;
    const C6: f32 = 0.000_154_035_3;
    const C7: f32 = 0.000_015_252_734;
    let mut out = [0.0f32; 8];
    for i in 0..8 {
        let y = (chunk[i] - max) * inv_t_log2;
        let in_range = y > -87.0;
        let yc = if in_range { y } else { 0.0 };
        let z = yc + MAGIC;
        let k = z.to_bits() as i32 - MAGIC_BITS;
        let f = yc - (z - MAGIC);
        let poly = ((((((C7 * f + C6) * f + C5) * f + C4) * f + C3) * f + C2) * f + C1) * f + 1.0;
        let scale = f32::from_bits(((k + 127) as u32) << 23);
        out[i] = if in_range { poly * scale } else { 0.0 };
    }
    f64::from(out[0])
        + f64::from(out[1])
        + f64::from(out[2])
        + f64::from(out[3])
        + f64::from(out[4])
        + f64::from(out[5])
        + f64::from(out[6])
        + f64::from(out[7])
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

fn max_f32(logits: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 support.
        return unsafe { max_f32_avx2(logits) };
    }
    logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_f32_avx2(logits: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let (chunks, rem) = logits.as_chunks::<32>();
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    for c in chunks {
        let p = c.as_ptr();
        // SAFETY: `c` is `[f32; 32]`.
        unsafe {
            m0 = _mm256_max_ps(m0, _mm256_loadu_ps(p));
            m1 = _mm256_max_ps(m1, _mm256_loadu_ps(p.add(8)));
            m2 = _mm256_max_ps(m2, _mm256_loadu_ps(p.add(16)));
            m3 = _mm256_max_ps(m3, _mm256_loadu_ps(p.add(24)));
        }
    }
    let m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    let mut lanes = [f32::NEG_INFINITY; 8];
    // SAFETY: `lanes` is `[f32; 8]`.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), m) };
    lanes.into_iter().chain(rem.iter().copied()).fold(f32::NEG_INFINITY, f32::max)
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

    #[test]
    fn fast_exp_tail_matches_std_exp() {
        let max = 12.5f32;
        for temp in [0.3f32, 0.7, 1.0, 1.8] {
            let inv_t_log2 = std::f32::consts::LOG2_E / temp;
            let mut max_rel_err = 0.0f64;
            for step in 0..200 {
                let base = max - (12.0 + step as f32 * 0.25) * temp;
                let chunk = std::array::from_fn(|i| base - i as f32 * 0.1 * temp);
                let got = fast_exp_tail_x8(chunk, max, inv_t_log2);
                let want: f64 = chunk.iter().map(|&l| f64::from(((l - max) / temp).exp())).sum();
                if want > 1e-24 {
                    max_rel_err = max_rel_err.max((got - want).abs() / want);
                }
            }
            assert!(max_rel_err < 1e-5, "temp {temp}: max_rel_err {max_rel_err}");
            // Masked (-inf) and deep-tail lanes contribute zero without NaN.
            let masked =
                [f32::NEG_INFINITY, max - 90.0 * temp, f32::NEG_INFINITY, max - 20.0 * temp, 0.0, 0.0, 0.0, 0.0];
            let got = fast_exp_tail_x8(masked, max, inv_t_log2);
            assert!(got.is_finite() && got > 0.0);
        }
    }

    #[test]
    fn filtered_sampling_and_verify_match_full_logits() {
        let vocab = 16_384usize;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut uniform = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let variants = [
            (SamplingParams { temperature: 0.7, top_p: 0.95, ..Default::default() }, None),
            (SamplingParams { temperature: 0.8, top_p: 0.9, ..Default::default() }, Some(2u32)),
            (SamplingParams { temperature: 1.0, top_k: 40, ..Default::default() }, None),
            (SamplingParams { temperature: 1.2, min_p: 0.05, top_p: 0.9, ..Default::default() }, Some(2u32)),
        ];
        for (vi, (params, masked_id)) in variants.into_iter().enumerate() {
            let params = SamplingParams { seed: Some(42 + vi as u64), ..params };
            let mut filt = Sampler::new(params.clone(), vocab, &[]);
            let mut full = Sampler::new(params.clone(), vocab, &[]);
            let dp = filt.device_filter_params(masked_id).expect("filterable");
            for round in 0..200 {
                let mut logits: Vec<f32> = (0..vocab).map(|_| uniform() * 14.0 - 20.0).collect();
                for k in 0..30 {
                    let id = ((uniform() * vocab as f32) as usize) % vocab;
                    logits[id] = 10.0 - k as f32 * 0.25;
                }
                let greedy_id = argmax(&logits);
                let max_logit = logits[greedy_id as usize];
                let floor = max_logit - dp[1];
                let mut ids = Vec::new();
                let mut vals = Vec::new();
                let mut tail = 0.0f64;
                for (id, &l) in logits.iter().enumerate() {
                    if Some(id as u32) == masked_id {
                        continue;
                    }
                    if l >= floor {
                        ids.push(id as u32);
                        vals.push(l);
                    } else {
                        tail += f64::from(((l - max_logit) / params.temperature).exp());
                    }
                }
                let row = FilteredRow {
                    greedy_id,
                    max_logit,
                    tail_sum: tail as f32,
                    candidates: (ids.len() <= SAMPLE_K_MAX).then_some((&ids, &vals)),
                };
                if round % 3 == 0 {
                    let draft = ids.get(round % ids.len().max(1)).copied().unwrap_or(0);
                    let a = match filt.verify_filtered(row, draft, masked_id) {
                        VerifyPick::Accept => None,
                        VerifyPick::Replace(id) => Some(id),
                        VerifyPick::Fallback => filt.verify_masked(&mut logits.clone(), draft, masked_id),
                    };
                    let b = full.verify_masked(&mut logits, draft, masked_id);
                    assert_eq!(a, b, "verify variant {vi} round {round}");
                } else {
                    let a = filt
                        .sample_filtered(row, masked_id)
                        .unwrap_or_else(|| filt.sample_masked(&mut logits.clone(), masked_id));
                    let b = full.sample_masked(&mut logits, masked_id);
                    assert_eq!(a, b, "sample variant {vi} round {round}");
                }
            }
        }
    }
}
