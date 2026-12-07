//! Fixed-coordinate dual-endpoint BPE corpus with narrow `u16` / wide `u32` storage.

use super::BpeTrainer;
use super::word::WithFirstLastIterator;
use crate::progress::ProgressBar;
use ahash::AHashMap;
use compact_str::CompactString;
use rayon::prelude::*;
use std::cmp::Reverse;
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

pub(super) const SEP: u32 = u32::MAX;

pub(super) trait Slot: Copy + Eq + Send + Sync {
    const SEP: Self;
    fn to_u32(self) -> u32;
    fn from_u32(id: u32) -> Self;
}

impl Slot for u16 {
    const SEP: Self = u16::MAX;
    #[inline(always)]
    fn to_u32(self) -> u32 { if self == u16::MAX { SEP } else { u32::from(self) } }
    #[inline(always)]
    fn from_u32(id: u32) -> Self { if id == SEP { u16::MAX } else { id as u16 } }
}

impl Slot for u32 {
    const SEP: Self = SEP;
    #[inline(always)]
    fn to_u32(self) -> u32 { self }
    #[inline(always)]
    fn from_u32(id: u32) -> Self { id }
}

pub(super) enum Slots {
    Narrow(Vec<u16>),
    Wide(Vec<u32>),
}

impl Slots {
    pub(super) fn len(&self) -> usize {
        match self { Self::Narrow(v) => v.len(), Self::Wide(v) => v.len() }
    }
}

macro_rules! build_slots {
    ($len:expr, $bound:expr, |$b:ident| $body:expr) => {
        if $bound < u16::MAX as usize {
            let mut $b = vec![u16::MAX; $len]; $body; Slots::Narrow($b)
        } else {
            let mut $b = vec![SEP; $len]; $body; Slots::Wide($b)
        }
    };
}

pub(super) fn compute_cuts<T: Slot>(slice: &[T], start: usize, end: usize, target: usize) -> Vec<usize> {
    let span = end.saturating_sub(start);
    if span <= 1 || target <= 1 {
        return vec![start, end];
    }
    let mut cuts = Vec::with_capacity(target + 1);
    cuts.push(start);
    for k in 1..target {
        let mut x = (start + span * k / target).max(cuts[cuts.len() - 1] + 1);
        while x < end && slice[x] != T::SEP {
            x += 1;
        }
        if x + 1 < end {
            cuts.push(x);
        }
    }
    cuts.push(end);
    cuts
}

pub(super) fn scan_live<T: Slot>(
    slice: &[T],
    start: usize,
    spans: &[u32],
    weights: &WeightRuns,
    max_len: usize,
    mut visit: impl FnMut(u32, u32, u32, u64) -> Result<()>,
) -> Result<()> {
    let (bound, mut run_end, mut wt) = ((start + slice.len()) as u32, 0u32, 1u64);
    let (mut prev, mut prev_p, mut prev_s, mut i) = (SEP, 0usize, 0usize, 1usize);
    while i < slice.len() {
        let cur = slice[i].to_u32();
        if cur == SEP {
            prev = SEP;
            i += 1;
            continue;
        }
        let s = spans[cur as usize] as usize;
        if prev != SEP && (prev_s + s <= 2 || prev_s + s < max_len) {
            let gp = (start + prev_p) as u32;
            if gp >= run_end {
                (wt, run_end) = weights.run_at(gp, bound);
            }
            visit(prev, cur, gp, wt)?;
        }
        (prev, prev_p, prev_s) = (cur, i, s);
        i += s;
    }
    Ok(())
}

pub(super) struct Corpus {
    pub(super) slots: Slots,
    pub(super) cuts: Vec<usize>,
    pub(super) weights: WeightRuns,
    pub(super) spans: Vec<u32>,
    pub(super) max_token_length: usize,
}

pub(super) struct WeightRuns {
    starts: Vec<u32>,
    values: Vec<u64>,
    unit_start: u32,
}

impl WeightRuns {
    #[inline]
    pub(super) fn run_at(&self, pos: u32, bound: u32) -> (u64, u32) {
        if pos >= self.unit_start {
            return (1, bound);
        }
        let i = self.starts.partition_point(|&s| s <= pos) - 1;
        (self.values[i], self.starts.get(i + 1).copied().unwrap_or(bound))
    }
}

impl Corpus {
    pub(super) fn build<S: AsRef<str> + Sync>(
        trainer: &BpeTrainer,
        entries: &[(S, u64)],
        w2id: &mut AHashMap<CompactString, u32>,
        id2w: &mut Vec<CompactString>,
        progress: &Option<ProgressBar>,
    ) -> Result<Self> {
        let (mut bmp, mut astral) = (vec![SEP; 1 << 16].into_boxed_slice(), AHashMap::new());
        for (id, tok) in id2w.iter().enumerate() {
            let mut cs = tok.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                if (c as u32) < (1 << 16) { bmp[c as usize] = id as u32; } else { astral.insert(c, id as u32); }
            }
        }
        let lookup = |c: char| -> Option<u32> {
            let id = if (c as u32) < (1 << 16) { bmp[c as usize] } else { astral.get(&c).copied().unwrap_or(SEP) };
            (id != SEP).then_some(id)
        };

        let has_affix = trainer.continuing_subword_prefix.as_deref().is_some_and(|s| !s.is_empty())
            || trainer.end_of_word_suffix.as_deref().is_some_and(|s| !s.is_empty());
        trainer.update_progress(progress, entries.len(), "Tokenize words");
        let workers = rayon::current_num_threads().max(1);
        let mut spans = vec![0u32; id2w.len()];
        let slot_bound = id2w.len().max(trainer.vocab_size);

        let (slots, weights) = if !has_affix {
            let base_len = spans.len();
            let chunk = entries.len().div_ceil(workers * 4).max(1);
            let measured: Vec<_> = entries
                .par_chunks(chunk)
                .enumerate()
                .map(|(ci, slice)| {
                    let (mut seen, mut heavy, mut unit) = (vec![false; base_len], Vec::new(), Vec::new());
                    for (off, (word, weight)) in slice.iter().enumerate() {
                        let mut len = 0u32;
                        for c in word.as_ref().chars() {
                            if let Some(id) = lookup(c) {
                                seen[id as usize] = true;
                                len += 1;
                            }
                        }
                        if len >= 2 && *weight > 0 {
                            let item = (ci * chunk + off, len, *weight);
                            if *weight == 1 { unit.push(item); } else { heavy.push(item); }
                        }
                    }
                    if let Some(p) = progress { p.inc(slice.len() as u64); }
                    (heavy, unit, seen)
                })
                .collect();

            let cap: usize = measured.iter().map(|(h, u, _)| h.len() + u.len()).sum();
            let mut words = Vec::with_capacity(cap);
            for (h, _, seen) in &measured {
                for (id, &hit) in seen.iter().enumerate() {
                    if hit { spans[id] = 1; }
                }
                words.extend_from_slice(h);
            }
            if workers > 1 {
                words.par_sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            } else {
                words.sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            }
            for (_, mut u, _) in measured {
                words.append(&mut u);
            }
            let (total_len, weights) = layout_words(&mut words)?;
            let slots = build_slots!(total_len, slot_bound.max(spans.len()), |b| {
                fill_plain(&mut b, &words, entries, &lookup, workers)
            });
            (slots, weights)
        } else {
            let (mut flat, mut heavy, mut unit, mut buf) = (Vec::new(), Vec::new(), Vec::new(), String::new());
            for (idx, (word, weight)) in entries.iter().enumerate() {
                let (off, mut len) = (flat.len(), 0u32);
                for (first, last, c) in word.as_ref().chars().with_first_and_last() {
                    if lookup(c).is_some()
                        && let Some(id) = trainer.intern_initial_char(c, first, last, &mut buf, w2id, id2w)?
                    {
                        if id as usize >= spans.len() { spans.resize(id as usize + 1, 0); }
                        spans[id as usize] = 1;
                        flat.push(id);
                        len += 1;
                    }
                }
                if len >= 2 && *weight > 0 {
                    let item = ((off, len as usize), len, *weight);
                    if *weight == 1 { unit.push(item); } else { heavy.push(item); }
                }
                if (idx + 1) % 1024 == 0 && let Some(p) = progress { p.inc(1024); }
            }
            if let Some(p) = progress { p.inc((entries.len() % 1024) as u64); }
            heavy.sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            heavy.append(&mut unit);
            let (total_len, weights) = layout_words(&mut heavy)?;
            let slots = build_slots!(total_len, slot_bound.max(spans.len()), |b| {
                for &((off, len), dst, _) in &heavy {
                    for (i, &id) in flat[off..off + len].iter().enumerate() {
                        b[dst as usize + i] = Slot::from_u32(id);
                    }
                }
            });
            (slots, weights)
        };
        trainer.finalize_progress(progress, entries.len(), "Tokenize words");

        let target = if workers <= 1 { 1 } else { (workers * 2).clamp(2, 32) };
        let cuts = match &slots {
            Slots::Narrow(v) => compute_cuts(v, 0, v.len(), target),
            Slots::Wide(v) => compute_cuts(v, 0, v.len(), target),
        };
        spans.reserve(trainer.vocab_size.saturating_sub(spans.len()));
        Ok(Self { slots, cuts, weights, spans, max_token_length: trainer.max_token_length.unwrap_or(usize::MAX) })
    }

    #[inline]
    pub(super) fn is_active(&self, id: u32) -> bool {
        self.spans.get(id as usize).is_some_and(|&s| s != 0)
    }

    #[inline]
    pub(super) fn activate(&mut self, pair: Pair, id: u32) {
        let span = self.spans[pair.0 as usize] + self.spans[pair.1 as usize];
        if id as usize >= self.spans.len() {
            self.spans.resize(id as usize + 1, 0);
        }
        self.spans[id as usize] = span;
    }
}

fn layout_words<T>(words: &mut [(T, u32, u64)]) -> Result<(usize, WeightRuns)> {
    let (mut starts, mut values, mut unit_start, mut pos) = (Vec::new(), Vec::new(), None, 1usize);
    for (_, slot, weight) in words.iter_mut() {
        let next = pos.checked_add(*slot as usize + 1).ok_or("BPE corpus exceeds usize")?;
        if next > u32::MAX as usize {
            return Err("BPE corpus exceeds u32 coordinate domain".into());
        }
        *slot = pos as u32;
        if values.last() != Some(weight) {
            starts.push(pos as u32);
            values.push(*weight);
            if *weight == 1 && unit_start.is_none() {
                unit_start = Some(pos as u32);
            }
        }
        pos = next;
    }
    let unit_start = match (unit_start, values.last()) {
        (Some(s), Some(&1)) => s,
        _ => pos as u32,
    };
    if starts.is_empty() {
        starts.push(0);
        values.push(0);
    }
    Ok((pos, WeightRuns { starts, values, unit_start }))
}

fn fill_plain<T: Slot, S: AsRef<str> + Sync, F: Fn(char) -> Option<u32> + Sync>(
    buf: &mut [T],
    words: &[(usize, u32, u64)],
    entries: &[(S, u64)],
    lookup: &F,
    workers: usize,
) {
    if words.is_empty() {
        return;
    }
    let group = words.len().div_ceil(workers * 4).max(1);
    let (mut slices, mut rest) = (Vec::new(), &mut buf[1..]);
    for (ci, wc) in words.chunks(group).enumerate() {
        let s0 = wc[0].1 as usize;
        let s1 = words.get((ci + 1) * group).map_or(s0 + rest.len(), |x| x.1 as usize);
        let (h, t) = rest.split_at_mut(s1 - s0);
        slices.push((wc, h));
        rest = t;
    }
    slices.into_par_iter().for_each(|(wc, out)| {
        let mut j = 0;
        for &(idx, _, _) in wc {
            for c in entries[idx].0.as_ref().chars() {
                if let Some(id) = lookup(c) {
                    out[j] = T::from_u32(id);
                    j += 1;
                }
            }
            j += 1;
        }
    });
}
