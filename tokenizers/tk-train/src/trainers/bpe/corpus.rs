//! Fixed-coordinate dual-endpoint BPE corpus with unified parallel 4-role affix layout.

use super::{BpeTrainer, intern_token};
use crate::progress::ProgressBar;
use ahash::AHashMap;
use compact_str::CompactString;
use rayon::prelude::*;
use std::cmp::Reverse;
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

pub(super) const SEP: u32 = u32::MAX;
pub(super) const RIGHT_TAG: u32 = 0x8000_0000;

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
    pub(super) occ_spans: Vec<u32>,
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
        let has_occ = !self.occ_spans.is_empty();
        while i < slice.len() {
            let cur = slice[i].to_u32();
            if cur == SEP {
                prev = SEP;
                i += 1;
                continue;
            }
            let s = if has_occ {
                (self.occ_spans[start + i] & !RIGHT_TAG) as usize
            } else {
                self.spans[cur as usize] as usize
            };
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
        let (sh, rm) = if has_affix { (2usize, 3usize) } else { (0, 0) };
        let dec = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
        let has_limit = trainer.limit_alphabet.is_some();
        let bmp_words = 1024usize << sh;
        let workers = rayon::current_num_threads().max(1);
        let chunk = entries.len().div_ceil(workers * 4).max(1);
        trainer.update_progress(progress, entries.len(), "Tokenize words");

        let parts: Vec<_> = entries
            .par_chunks(chunk)
            .enumerate()
            .map(|(ci, slice)| {
                let mut bmp = vec![0u64; bmp_words];
                let mut high = AHashMap::<char, u8>::new();
                let mut freqs = AHashMap::<char, u64>::new();
                let (mut heavy, mut unit) = (Vec::new(), Vec::new());
                for (off, (word, weight)) in slice.iter().enumerate() {
                    let s = word.as_ref();
                    let mut len = 0u32;
                    if !has_affix && !has_limit {
                        for c in s.chars() {
                            let u = c as u32;
                            if u < 65_536 {
                                bmp[(u >> 6) as usize] |= 1u64 << (u & 63);
                            } else {
                                high.insert(c, 1);
                            }
                            len += 1;
                        }
                    } else {
                        let end = s.len();
                        for (bi, c) in s.char_indices() {
                            let r = char_role(bi, c, end) & rm;
                            let u = c as u32;
                            if u < 65_536 {
                                let idx = ((u as usize) << sh) | r;
                                bmp[idx >> 6] |= 1u64 << (idx & 63);
                            } else {
                                *high.entry(c).or_default() |= 1u8 << r;
                            }
                            if has_limit {
                                *freqs.entry(c).or_default() =
                                    freqs.get(&c).copied().unwrap_or(0).saturating_add(*weight);
                            }
                            len += 1;
                        }
                    }
                    if !has_limit && len >= 2 && *weight > 0 {
                        [&mut heavy, &mut unit][usize::from(*weight == 1)].push((
                            ci * chunk + off,
                            len,
                            *weight,
                        ));
                    }
                }
                if let Some(p) = progress {
                    p.inc(slice.len() as u64);
                }
                (bmp, high, freqs, heavy, unit)
            })
            .collect();

        let (mut w2id, mut id2w) = (
            AHashMap::with_capacity(trainer.vocab_size),
            Vec::with_capacity(trainer.vocab_size),
        );
        for t in &trainer.special_tokens {
            let _ = intern_token(&t.content, &mut w2id, &mut id2w)?;
        }

        let mut seen_bmp = vec![0u64; bmp_words];
        let mut cmap: AHashMap<char, (u8, u64)> = trainer
            .initial_alphabet
            .iter()
            .map(|&c| (c, (0u8, u64::MAX)))
            .collect();
        let mut words = Vec::with_capacity(if has_limit {
            0
        } else {
            parts.iter().map(|p| p.3.len() + p.4.len()).sum()
        });
        for (b, h, f, heavy, _) in &parts {
            seen_bmp
                .iter_mut()
                .zip(b.iter())
                .for_each(|(x, &y)| *x |= y);
            for (&c, &m) in h {
                cmap.entry(c).or_default().0 |= m;
            }
            for (&c, &cnt) in f {
                let e = &mut cmap.entry(c).or_default().1;
                *e = e.saturating_add(cnt);
            }
            if !has_limit {
                words.extend_from_slice(heavy);
            }
        }
        let mask_bits = (1u64 << (1usize << sh)) - 1;
        for (wi, &word_bits) in seen_bmp.iter().enumerate() {
            if word_bits == 0 {
                continue;
            }
            if !has_affix {
                let mut m = word_bits;
                while m != 0 {
                    if let Some(c) = char::from_u32(wi as u32 * 64 + m.trailing_zeros()) {
                        cmap.entry(c).or_default().0 |= 1;
                    }
                    m &= m - 1;
                }
            } else {
                for sub in 0..16usize {
                    let nib = ((word_bits >> (sub * 4)) & mask_bits) as u8;
                    if nib != 0
                        && let Some(c) = char::from_u32((wi * 16 + sub) as u32)
                    {
                        cmap.entry(c).or_default().0 |= nib;
                    }
                }
            }
        }

        let mut chars: Vec<(char, u8, u64)> =
            cmap.into_iter().map(|(c, (m, f))| (c, m, f)).collect();
        if let Some(limit) = trainer.limit_alphabet
            && chars.len() > limit
        {
            chars.sort_unstable_by_key(|&(c, _, f)| (Reverse(f), c as u32));
            chars.truncate(limit);
        }
        chars.sort_unstable_by_key(|&(c, _, _)| c as u32);

        let mut bmp_id = vec![SEP; 65_536 << sh];
        let mut high_id = AHashMap::<(char, u8), u32>::new();
        let (mut spans, mut utf8, mut buf) = (vec![0u32; id2w.len()], [0u8; 4], String::new());

        for &(c, mask, _) in &chars {
            let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
            let plain_active = if !has_affix {
                mask != 0
            } else {
                (0..4).any(|r| (mask & (1 << r)) != 0 && !dec[r])
            };
            spans.resize(spans.len().max(id as usize + 1), 0);
            spans[id as usize] |= u32::from(plain_active);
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
        for (r, &is_dec) in dec.iter().enumerate().skip(1) {
            if !is_dec {
                continue;
            }
            let (p, s) = (
                if (r & 1) != 0 { pre } else { "" },
                if (r & 2) != 0 { suf } else { "" },
            );
            for &(c, mask, _) in &chars {
                if (mask & (1 << r)) == 0 {
                    continue;
                }
                buf.clear();
                buf.extend([p, c.encode_utf8(&mut utf8), s]);
                let (id, _) = intern_token(&buf, &mut w2id, &mut id2w)?;
                spans.resize(spans.len().max(id as usize + 1), 0);
                spans[id as usize] = 1;
                if (c as u32) < 65_536 {
                    bmp_id[((c as usize) << sh) | r] = id;
                } else {
                    high_id.insert((c, r as u8), id);
                }
            }
        }

        let lookup = |c: char, r: usize| -> u32 {
            if (c as u32) < 65_536 {
                bmp_id[((c as usize) << sh) | (r & rm)]
            } else {
                high_id.get(&(c, (r & rm) as u8)).copied().unwrap_or(SEP)
            }
        };

        let mut unit_tail = Vec::new();
        if has_limit {
            let measured: Vec<_> = entries
                .par_chunks(chunk)
                .enumerate()
                .map(|(ci, slice)| {
                    let (mut heavy, mut unit) = (Vec::new(), Vec::new());
                    for (off, (word, weight)) in slice.iter().enumerate() {
                        if *weight == 0 {
                            continue;
                        }
                        let s = word.as_ref();
                        let (end, mut len) = (s.len(), 0u32);
                        for (bi, c) in s.char_indices() {
                            if lookup(c, char_role(bi, c, end)) != SEP {
                                len += 1;
                            }
                        }
                        if len >= 2 {
                            [&mut heavy, &mut unit][usize::from(*weight == 1)].push((
                                ci * chunk + off,
                                len,
                                *weight,
                            ));
                        }
                    }
                    (heavy, unit)
                })
                .collect();
            words.reserve(measured.iter().map(|m| m.0.len() + m.1.len()).sum());
            for (mut h, u) in measured {
                words.append(&mut h);
                unit_tail.push(u);
            }
        }

        if workers > 1 {
            words.par_sort_unstable_by_key(|&(_, _, w)| Reverse(w));
        } else {
            words.sort_unstable_by_key(|&(_, _, w)| Reverse(w));
        }
        if has_limit {
            for mut u in unit_tail {
                words.append(&mut u);
            }
        } else {
            for (_, _, _, _, mut u) in parts {
                words.append(&mut u);
            }
        }

        let (total_len, weights) = layout_words(&mut words)?;
        let bound = id2w.len().max(trainer.vocab_size).max(spans.len());
        let slots = build_slots!(total_len, bound, |b| fill_slots(
            &mut b,
            &words,
            entries,
            &lookup,
            has_affix || has_limit,
            workers
        ));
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
                occ_spans: Vec::new(),
                max_token_length: trainer.max_token_length.unwrap_or(usize::MAX),
            },
        ))
    }

    #[inline]
    pub(super) fn is_active(&self, id: u32) -> bool {
        self.spans.get(id as usize).is_some_and(|&s| s != 0)
    }

    pub(super) fn ensure_occ_spans(&mut self) {
        if !self.occ_spans.is_empty() {
            return;
        }
        let n = with_slots!(&self.slots, |v| v.len());
        let mut occ = vec![0u32; n];
        with_slots!(&self.slots, |v| {
            let mut i = 1usize;
            while i < v.len() {
                let cur = v[i].to_u32();
                if cur == SEP {
                    i += 1;
                } else {
                    let s = self.spans[cur as usize];
                    occ[i] = s;
                    if s > 1 {
                        occ[i + s as usize - 1] = s | RIGHT_TAG;
                    }
                    i += s as usize;
                }
            }
        });
        self.occ_spans = occ;
    }

    #[inline]
    pub(super) fn activate(&mut self, pair: Pair, id: u32) {
        self.spans.resize(self.spans.len().max(id as usize + 1), 0);
        if self.occ_spans.is_empty() {
            self.spans[id as usize] = self.spans[pair.0 as usize] + self.spans[pair.1 as usize];
        } else {
            self.spans[id as usize] = 1;
        }
    }
}

fn layout_words<T>(words: &mut [(T, u32, u64)]) -> Result<(usize, WeightRuns)> {
    let (mut runs, mut pos) = (Vec::<(u32, u64)>::new(), 1usize);
    for (_, slot, weight) in words.iter_mut() {
        let next = pos
            .checked_add(*slot as usize + 1)
            .ok_or("BPE corpus exceeds usize")?;
        u32::try_from(next).map_err(|_| "BPE corpus exceeds u32 coordinate domain")?;
        if next >= RIGHT_TAG as usize {
            return Err("BPE corpus exceeds 2^31 slot span domain".into());
        }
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

fn fill_slots<T: Slot, S: AsRef<str> + Sync, F: Fn(char, usize) -> u32 + Sync>(
    buf: &mut [T],
    words: &[(usize, u32, u64)],
    entries: &[(S, u64)],
    lookup: &F,
    check_roles: bool,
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
        if !check_roles {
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
                    let id = lookup(c, char_role(bi, c, end));
                    if id != SEP {
                        out[j] = T::from_u32(id);
                        j += 1;
                    }
                }
                j += 1;
            }
        }
    });
}
