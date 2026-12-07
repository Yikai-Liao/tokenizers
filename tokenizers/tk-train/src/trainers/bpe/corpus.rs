//! Fixed-coordinate dual-endpoint BPE corpus with parallel 4-role affix & word layout.

use super::word::WithFirstLastIterator;
use super::{BpeTrainer, intern_token};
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
    fn to_u32(self) -> u32 {
        if self == u16::MAX {
            SEP
        } else {
            u32::from(self)
        }
    }
    #[inline(always)]
    fn from_u32(id: u32) -> Self {
        id as u16
    }
}

impl Slot for u32 {
    const SEP: Self = SEP;
    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }
    #[inline(always)]
    fn from_u32(id: u32) -> Self {
        id
    }
}

pub(super) enum Slots {
    Narrow(Vec<u16>),
    Wide(Vec<u32>),
}

macro_rules! with_slots {
    ($s:expr, |$v:ident| $body:expr) => {
        match $s {
            super::corpus::Slots::Narrow($v) => $body,
            super::corpus::Slots::Wide($v) => $body,
        }
    };
}
pub(super) use with_slots;

macro_rules! build_slots {
    ($len:expr, $bound:expr, |$b:ident| $body:expr) => {
        if $bound < u16::MAX as usize {
            let mut $b = vec![u16::MAX; $len];
            $body;
            Slots::Narrow($b)
        } else {
            let mut $b = vec![SEP; $len];
            $body;
            Slots::Wide($b)
        }
    };
}

fn compute_cuts<T: Slot>(slice: &[T], target: usize) -> Vec<usize> {
    let end = slice.len();
    if end <= 1 || target <= 1 {
        return vec![0, end];
    }
    let mut cuts = Vec::with_capacity(target + 1);
    cuts.push(0);
    for k in 1..target {
        let mut x = (end * k / target).max(cuts[cuts.len() - 1] + 1);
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

pub(super) struct Corpus {
    pub(super) slots: Slots,
    pub(super) cuts: Vec<usize>,
    pub(super) weights: WeightRuns,
    pub(super) spans: Vec<u32>,
    pub(super) max_token_length: usize,
}

pub(super) struct WeightRuns {
    runs: Vec<(u32, u64)>,
    unit_start: u32,
}

impl WeightRuns {
    #[inline]
    pub(super) fn run_at(&self, pos: u32, bound: u32) -> (u64, u32) {
        if pos >= self.unit_start {
            return (1, bound);
        }
        let i = self.runs.partition_point(|&(s, _)| s <= pos) - 1;
        (self.runs[i].1, self.runs.get(i + 1).map_or(bound, |r| r.0))
    }
}

#[inline(always)]
fn char_role(bi: usize, c: char, end: usize) -> usize {
    usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1)
}

impl Corpus {
    pub(super) fn scan_live<T: Slot>(
        &self,
        slice: &[T],
        start: usize,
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
            let s = self.spans[cur as usize] as usize;
            if prev != SEP && (prev_s + s <= 2 || prev_s + s < self.max_token_length) {
                let gp = (start + prev_p) as u32;
                if gp >= run_end {
                    (wt, run_end) = self.weights.run_at(gp, bound);
                }
                visit(prev, cur, gp, wt)?;
            }
            (prev, prev_p, prev_s) = (cur, i, s);
            i += s;
        }
        Ok(())
    }

    pub(super) fn build<S: AsRef<str> + Sync>(
        trainer: &BpeTrainer,
        entries: &[(S, u64)],
        progress: &Option<ProgressBar>,
    ) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, Self)> {
        let pre = trainer.continuing_subword_prefix.as_deref().unwrap_or("");
        let suf = trainer.end_of_word_suffix.as_deref().unwrap_or("");
        let has_affix = !pre.is_empty() || !suf.is_empty();
        let workers = rayon::current_num_threads().max(1);
        trainer.update_progress(progress, entries.len(), "Tokenize words");

        let (w2id, id2w, slots, weights, mut spans) = if trainer.limit_alphabet.is_none() {
            let (sh, rm) = if has_affix { (2usize, 3usize) } else { (0, 0) };
            let dec = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
            let bmp_words = 1024usize << sh;
            let (mut w2id, mut id2w) = (
                AHashMap::with_capacity(trainer.vocab_size),
                Vec::with_capacity(trainer.vocab_size),
            );
            for t in &trainer.special_tokens {
                let _ = intern_token(&t.content, &mut w2id, &mut id2w)?;
            }
            let chunk = entries.len().div_ceil(workers * 4).max(1);
            let parts: Vec<_> = entries
                .par_chunks(chunk)
                .enumerate()
                .map(|(ci, slice)| {
                    let mut bmp = vec![0u64; bmp_words];
                    let mut high = AHashMap::<(char, u8), (usize, u32)>::new();
                    let mut first_dec = Vec::<((usize, u32), char, u8)>::new();
                    let (mut heavy, mut unit) = (Vec::new(), Vec::new());
                    for (off, (word, weight)) in slice.iter().enumerate() {
                        let g_idx = ci * chunk + off;
                        let s = word.as_ref();
                        let mut len = 0u32;
                        if !has_affix {
                            for c in s.chars() {
                                let u = c as u32;
                                if u < 65_536 {
                                    bmp[(u >> 6) as usize] |= 1u64 << (u & 63);
                                } else {
                                    high.entry((c, 0)).or_insert((g_idx, len));
                                }
                                len += 1;
                            }
                        } else {
                            let end = s.len();
                            for (bi, c) in s.char_indices() {
                                let r = char_role(bi, c, end);
                                let u = c as u32;
                                if u < 65_536 {
                                    let idx = ((u as usize) << 2) | r;
                                    let mask = 1u64 << (idx & 63);
                                    let cell = &mut bmp[idx >> 6];
                                    if (*cell & mask) == 0 {
                                        *cell |= mask;
                                        if dec[r] {
                                            first_dec.push(((g_idx, len), c, r as u8));
                                        }
                                    }
                                } else {
                                    high.entry((c, r as u8)).or_insert((g_idx, len));
                                }
                                len += 1;
                            }
                        }
                        if len >= 2 && *weight > 0 {
                            [&mut heavy, &mut unit][usize::from(*weight == 1)]
                                .push((g_idx, len, *weight));
                        }
                    }
                    if let Some(p) = progress {
                        p.inc(slice.len() as u64);
                    }
                    (bmp, high, first_dec, heavy, unit)
                })
                .collect();

            let mut seen_bmp = vec![0u64; bmp_words];
            let mut first_map = AHashMap::<(char, u8), (usize, u32)>::new();
            let mut words = Vec::with_capacity(parts.iter().map(|p| p.3.len() + p.4.len()).sum());
            for (b, h, fd, heavy, _) in &parts {
                seen_bmp
                    .iter_mut()
                    .zip(b.iter())
                    .for_each(|(x, &y)| *x |= y);
                for (&k, &pos) in h {
                    let e = first_map.entry(k).or_insert(pos);
                    if pos < *e {
                        *e = pos;
                    }
                }
                for &(pos, c, r) in fd {
                    let e = first_map.entry((c, r)).or_insert(pos);
                    if pos < *e {
                        *e = pos;
                    }
                }
                words.extend_from_slice(heavy);
            }

            let mut cmap: AHashMap<char, bool> = trainer
                .initial_alphabet
                .iter()
                .map(|&c| (c, false))
                .collect();
            for (wi, &word_bits) in seen_bmp.iter().enumerate() {
                if word_bits == 0 {
                    continue;
                }
                if !has_affix {
                    let mut m = word_bits;
                    while m != 0 {
                        if let Some(c) = char::from_u32(wi as u32 * 64 + m.trailing_zeros()) {
                            cmap.insert(c, true);
                        }
                        m &= m - 1;
                    }
                } else {
                    for sub in 0..16usize {
                        let nib = ((word_bits >> (sub * 4)) & 0xF) as u8;
                        if nib != 0
                            && let Some(c) = char::from_u32((wi * 16 + sub) as u32)
                        {
                            let active = (0..4).any(|r| (nib & (1 << r)) != 0 && !dec[r]);
                            cmap.insert(c, active);
                        }
                    }
                }
            }
            for &(c, r) in first_map.keys() {
                if (c as u32) >= 65_536 {
                    *cmap.entry(c).or_insert(false) |= !dec[r as usize];
                }
            }
            let mut chars: Vec<_> = cmap.into_iter().collect();
            chars.sort_unstable_by_key(|&(c, _)| c as u32);
            let mut bmp_id = vec![SEP; 65_536 << sh];
            let mut high_id = AHashMap::<(char, u8), u32>::new();
            let (mut spans, mut utf8, mut buf) = (vec![0u32; id2w.len()], [0u8; 4], String::new());
            for (c, active) in chars {
                let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
                spans.resize(spans.len().max(id as usize + 1), 0);
                spans[id as usize] |= u32::from(active);
                for (r, &is_dec) in dec.iter().enumerate().take(1 << sh) {
                    if !is_dec {
                        if (c as u32) < 65_536 {
                            bmp_id[((c as usize) << sh) | r] = id;
                        } else {
                            high_id.insert((c, r as u8), id);
                        }
                    }
                }
            }
            if has_affix {
                let mut dec_list: Vec<_> = first_map
                    .into_iter()
                    .filter(|&((_, r), _)| dec[r as usize])
                    .map(|((c, r), pos)| (pos, c, r))
                    .collect();
                dec_list.sort_unstable_by_key(|&(pos, _, _)| pos);
                for (_, c, r) in dec_list {
                    let p = if (r & 1) != 0 { pre } else { "" };
                    let s = if (r & 2) != 0 { suf } else { "" };
                    buf.clear();
                    buf.extend([p, c.encode_utf8(&mut utf8), s]);
                    let (id, _) = intern_token(&buf, &mut w2id, &mut id2w)?;
                    spans.resize(spans.len().max(id as usize + 1), 0);
                    spans[id as usize] = 1;
                    if (c as u32) < 65_536 {
                        bmp_id[((c as usize) << sh) | (r as usize)] = id;
                    } else {
                        high_id.insert((c, r), id);
                    }
                }
            }
            if workers > 1 {
                words.par_sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            } else {
                words.sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            }
            for (_, _, _, _, mut u) in parts {
                words.append(&mut u);
            }
            let (total_len, weights) = layout_words(&mut words)?;
            let bound = id2w.len().max(trainer.vocab_size).max(spans.len());
            let lookup = |c: char, r: usize| -> u32 {
                if (c as u32) < 65_536 {
                    bmp_id[((c as usize) << sh) | (r & rm)]
                } else {
                    high_id[&(c, (r & rm) as u8)]
                }
            };
            let slots = build_slots!(total_len, bound, |b| fill_fast(
                &mut b, &words, entries, &lookup, has_affix, workers
            ));
            (w2id, id2w, slots, weights, spans)
        } else {
            let (mut w2id, mut id2w) = trainer.init_vocab_sequential(entries);
            let mut spans = vec![0u32; id2w.len()];
            let (mut flat, mut words, mut buf) = (Vec::new(), Vec::new(), String::new());
            for (word, weight) in entries {
                let (off, mut len) = (flat.len(), 0u32);
                for (first, last, c) in word.as_ref().chars().with_first_and_last() {
                    if let Some(id) = trainer
                        .intern_initial_char(c, first, last, &mut buf, &mut w2id, &mut id2w)?
                    {
                        spans.resize(spans.len().max(id as usize + 1), 0);
                        spans[id as usize] = 1;
                        flat.push(id);
                        len += 1;
                    }
                }
                if len >= 2 && *weight > 0 {
                    words.push(((off, len as usize), len, *weight));
                }
            }
            if let Some(p) = progress {
                p.inc(entries.len() as u64);
            }
            words.sort_unstable_by_key(|&(_, _, w)| Reverse(w));
            let (total_len, weights) = layout_words(&mut words)?;
            let bound = id2w.len().max(trainer.vocab_size).max(spans.len());
            let slots = build_slots!(total_len, bound, |b| {
                for &((off, len), dst, _) in &words {
                    for (i, &id) in flat[off..off + len].iter().enumerate() {
                        b[dst as usize + i] = Slot::from_u32(id);
                    }
                }
            });
            (w2id, id2w, slots, weights, spans)
        };
        trainer.finalize_progress(progress, entries.len(), "Tokenize words");
        let target = if workers <= 1 {
            1
        } else {
            (workers * 2).min(32)
        };
        let cuts = with_slots!(&slots, |v| compute_cuts(v, target));
        spans.reserve(trainer.vocab_size.saturating_sub(spans.len()));
        Ok((
            w2id,
            id2w,
            Self {
                slots,
                cuts,
                weights,
                spans,
                max_token_length: trainer.max_token_length.unwrap_or(usize::MAX),
            },
        ))
    }

    #[inline]
    pub(super) fn is_active(&self, id: u32) -> bool {
        self.spans.get(id as usize).is_some_and(|&s| s != 0)
    }

    #[inline]
    pub(super) fn activate(&mut self, pair: Pair, id: u32) {
        let span = self.spans[pair.0 as usize] + self.spans[pair.1 as usize];
        self.spans.resize(self.spans.len().max(id as usize + 1), 0);
        self.spans[id as usize] = span;
    }
}

fn layout_words<T>(words: &mut [(T, u32, u64)]) -> Result<(usize, WeightRuns)> {
    let (mut runs, mut pos) = (Vec::<(u32, u64)>::new(), 1usize);
    for (_, slot, weight) in words.iter_mut() {
        let next = pos
            .checked_add(*slot as usize + 1)
            .ok_or("BPE corpus exceeds usize")?;
        u32::try_from(next).map_err(|_| "BPE corpus exceeds u32 coordinate domain")?;
        if runs.last().map(|r| r.1) != Some(*weight) {
            runs.push((pos as u32, *weight));
        }
        *slot = pos as u32;
        pos = next;
    }
    let unit_start = runs.last().filter(|r| r.1 == 1).map_or(pos as u32, |r| r.0);
    if runs.is_empty() {
        runs.push((0, 0));
    }
    Ok((pos, WeightRuns { runs, unit_start }))
}

fn fill_fast<T: Slot, S: AsRef<str> + Sync, F: Fn(char, usize) -> u32 + Sync>(
    buf: &mut [T],
    words: &[(usize, u32, u64)],
    entries: &[(S, u64)],
    lookup: &F,
    has_affix: bool,
    workers: usize,
) {
    if words.is_empty() {
        return;
    }
    let group = words.len().div_ceil(workers * 4).max(1);
    let (mut slices, mut rest) = (Vec::new(), &mut buf[1..]);
    for (ci, wc) in words.chunks(group).enumerate() {
        let s0 = wc[0].1 as usize;
        let s1 = words
            .get((ci + 1) * group)
            .map_or(s0 + rest.len(), |x| x.1 as usize);
        let (h, t) = rest.split_at_mut(s1 - s0);
        slices.push((wc, h));
        rest = t;
    }
    slices.into_par_iter().for_each(|(wc, out)| {
        let mut j = 0;
        if !has_affix {
            for &(idx, _, _) in wc {
                for c in entries[idx].0.as_ref().chars() {
                    out[j] = T::from_u32(lookup(c, 0));
                    j += 1;
                }
                j += 1;
            }
        } else {
            for &(idx, _, _) in wc {
                let s = entries[idx].0.as_ref();
                let end = s.len();
                for (bi, c) in s.char_indices() {
                    out[j] = T::from_u32(lookup(c, char_role(bi, c, end)));
                    j += 1;
                }
                j += 1;
            }
        }
    });
}
