//! Self-describing fixed-coordinate BPE engine: parallel feed, 24-byte inline/slice positions,
//! 65-slot lazy monotonic radix queue, L2 Count-Min watermark filter, and lock-free stripe merges.

use super::{BpeTrainer, intern_token};
use crate::progress::ProgressBar;
use ahash::{AHashMap, RandomState};
use compact_str::CompactString;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

const SPAN_TAG: u32 = 0x8000_0000;
const MULTI_TAG: u32 = 0x4000_0000;
const ID_MASK: u32 = 0x3FFF_FFFF;
pub(super) const SEP: u32 = ID_MASK;

const SHARDS: usize = 64;
const RADIX_SLOTS: usize = u64::BITS as usize + 1;
const UNICODE_LEN: usize = char::MAX as usize + 1;
const PAGE_BITS: usize = 10;
const PAGE_LEN: usize = 1 << PAGE_BITS;
const PARALLEL_OCC: usize = 4096;
const CM_BITS: usize = 23;
const CM_LEN: usize = 1 << CM_BITS;

type CountMap = AHashMap<CompactString, u64>;
type Delta = (u64, i64, Positions);

pub(super) fn count_feed<I, S, F>(iterator: I, process: &F) -> Result<CountMap>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
    F: Fn(&str) -> Result<Vec<String>> + Sync,
{
    let add = |m: &mut CountMap, w: String| -> bool {
        if let Some(c) = m.get_mut(w.as_str()) {
            *c += 1;
            return false;
        }
        let cs = if w.capacity() <= w.len() + 16 {
            CompactString::from(w)
        } else {
            CompactString::new(&w)
        };
        m.insert(cs, 1);
        true
    };
    let workers = rayon::current_num_threads();
    if workers <= 1 {
        let mut m = CountMap::new();
        for seq in iterator {
            for w in process(seq.as_ref())? {
                add(&mut m, w);
            }
        }
        return Ok(m);
    }
    let hasher = RandomState::new();
    let shards: [Mutex<CountMap>; SHARDS] =
        std::array::from_fn(|_| Mutex::new(CountMap::with_hasher(hasher.clone())));
    let flush = |local: &mut CountMap, out: &mut [Vec<(CompactString, u64)>; SHARDS]| {
        for (w, c) in local.drain() {
            out[(hasher.hash_one(w.as_str()) as usize) & (SHARDS - 1)].push((w, c));
        }
        for (sh, b) in shards.iter().zip(out.iter_mut()) {
            if !b.is_empty() {
                let mut m = sh.lock().unwrap();
                for (w, c) in b.drain(..) {
                    *m.entry(w).or_default() += c;
                }
            }
        }
    };
    let (mut iter, mut singles) = (iterator.fuse(), workers);
    std::iter::from_fn(move || {
        let take = if singles > 0 {
            singles -= 1;
            1
        } else {
            512
        };
        let b: Vec<_> = iter.by_ref().take(take).collect();
        (!b.is_empty()).then_some(b)
    })
    .par_bridge()
    .try_fold(
        || {
            (
                CountMap::with_capacity_and_hasher(32_768, hasher.clone()),
                std::array::from_fn(|_| Vec::new()),
            )
        },
        |(mut local, mut out), batch| -> Result<_> {
            for seq in batch {
                for w in process(seq.as_ref())? {
                    if add(&mut local, w) && local.len() >= 32_768 {
                        flush(&mut local, &mut out);
                    }
                }
            }
            Ok((local, out))
        },
    )
    .try_for_each(|res| -> Result<()> {
        let (mut local, mut out) = res?;
        if !local.is_empty() {
            flush(&mut local, &mut out);
        }
        Ok(())
    })?;
    let maps = shards.map(|m| m.into_inner().unwrap());
    let mut out = CountMap::with_capacity(maps.iter().map(|m| m.len()).sum());
    for m in maps {
        out.extend(m);
    }
    Ok(out)
}

#[derive(Clone)]
pub(super) enum Positions {
    Inline(u8, [u32; 5]),
    Heap(Vec<u32>),
}

impl Default for Positions {
    fn default() -> Self {
        Self::Inline(0, [0; 5])
    }
}

impl Positions {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Inline(n, _) => *n as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(n, a) => &a[..*n as usize],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn range(&self, lo: u32, hi: u32) -> &[u32] {
        let s = self.as_slice();
        let a = s.partition_point(|&p| p < lo);
        &s[a..a + s[a..].partition_point(|&p| p < hi)]
    }

    #[inline]
    fn push(&mut self, pos: u32) {
        match self {
            Self::Inline(n, a) if (*n as usize) < 5 => {
                a[*n as usize] = pos;
                *n += 1;
            }
            Self::Inline(_, a) => {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(a);
                v.push(pos);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(pos),
        }
    }

    fn concat(parts: &mut [Self]) -> Self {
        if parts.len() <= 1 {
            return parts.first_mut().map(std::mem::take).unwrap_or_default();
        }
        let total: usize = parts.iter().map(Self::len).sum();
        if total <= 5 {
            let (mut a, mut k) = ([0u32; 5], 0);
            for p in parts.iter_mut() {
                let s = p.as_slice();
                a[k..k + s.len()].copy_from_slice(s);
                k += s.len();
                *p = Self::default();
            }
            return Self::Inline(k as u8, a);
        }
        let mut out = Vec::with_capacity(total);
        for p in parts.iter_mut() {
            out.extend_from_slice(p.as_slice());
            *p = Self::default();
        }
        Self::Heap(out)
    }

    fn merge(a: Self, b: Self) -> Self {
        let (sa, sb) = (a.as_slice(), b.as_slice());
        let (mut out, mut i, mut j) = (Positions::default(), 0, 0);
        if sa.len() + sb.len() > 5 {
            out = Self::Heap(Vec::with_capacity(sa.len() + sb.len()));
        }
        while i < sa.len() && j < sb.len() {
            if sa[i] <= sb[j] {
                out.push(sa[i]);
                j += usize::from(sa[i] == sb[j]);
                i += 1;
            } else {
                out.push(sb[j]);
                j += 1;
            }
        }
        for &x in &sa[i..] {
            out.push(x);
        }
        for &x in &sb[j..] {
            out.push(x);
        }
        out
    }
}

#[inline]
fn run_at(runs: &[(u32, u64)], unit_start: u32, pos: u32, bound: u32) -> (u64, u32) {
    if pos >= unit_start {
        return (1, bound);
    }
    let i = runs.partition_point(|&(s, _)| s <= pos) - 1;
    (runs[i].1, runs.get(i + 1).map_or(bound, |r| r.0))
}

#[inline(always)]
fn char_role(bi: usize, c: char, end: usize) -> usize {
    usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1)
}

pub(super) struct Corpus {
    slots: Vec<u32>,
    cuts: Vec<usize>,
    runs: Vec<(u32, u64)>,
    unit_start: u32,
    max_len: usize,
}

impl Corpus {
    fn scan_live(
        &self,
        slice: &[u32],
        start: usize,
        mut visit: impl FnMut(u32, u32, u32, u64) -> Result<()>,
    ) -> Result<()> {
        let (bound, mut run_end, mut wt) = ((start + slice.len()) as u32, 0u32, 1u64);
        let (mut prev, mut prev_p, mut prev_s, mut i) = (SEP, 0usize, 0usize, 1usize);
        while i < slice.len() {
            let v = slice[i];
            if v == SEP {
                prev = SEP;
                i += 1;
                continue;
            }
            let (cur, s) = if (v & MULTI_TAG) == 0 {
                (v, 1)
            } else {
                (v & ID_MASK, (slice[i + 1] & !SPAN_TAG) as usize)
            };
            if prev != SEP && (prev_s + s <= 2 || prev_s + s < self.max_len) {
                let gp = (start + prev_p) as u32;
                if gp >= run_end {
                    (wt, run_end) = run_at(&self.runs, self.unit_start, gp, bound);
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
        let (sh, has_limit) = (
            if has_affix { 2usize } else { 0 },
            trainer.limit_alphabet.is_some(),
        );
        let dec = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
        let workers = rayon::current_num_threads().max(1);
        let chunk = entries.len().div_ceil(workers * 4).max(1);
        trainer.update_progress(progress, entries.len(), "Tokenize words");

        let mut seen: Vec<AtomicU8> = (0..if has_limit { 0 } else { UNICODE_LEN })
            .map(|_| AtomicU8::new(0))
            .collect();
        if !has_limit {
            for &c in &trainer.initial_alphabet {
                *seen[c as usize].get_mut() = 0x80;
            }
        }
        let parts: Vec<_> = entries
            .par_chunks(chunk)
            .enumerate()
            .map(|(ci, slice)| {
                let (mut local, mut wlist) = (AHashMap::<char, (u8, u64)>::new(), Vec::new());
                for (off, (word, weight)) in slice.iter().enumerate() {
                    let (s, mut len) = (word.as_ref(), 0u32);
                    for (bi, c) in s.char_indices() {
                        let r = if has_affix {
                            char_role(bi, c, s.len())
                        } else {
                            0
                        };
                        if !has_limit {
                            let (cell, bit) = (&seen[c as usize], 1u8 << r);
                            if (cell.load(Ordering::Relaxed) & bit) == 0 {
                                cell.fetch_or(bit, Ordering::Relaxed);
                            }
                        } else {
                            let e = local.entry(c).or_default();
                            e.0 |= 1 << r;
                            e.1 = e.1.saturating_add(*weight);
                        }
                        len += 1;
                    }
                    if !has_limit && len >= 2 && *weight > 0 {
                        wlist.push((ci * chunk + off, len, *weight));
                    }
                }
                if let Some(p) = progress {
                    p.inc(slice.len() as u64);
                }
                (local, wlist)
            })
            .collect();

        let mut words = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
        let mut cmap: AHashMap<char, (u8, u64)> = if has_limit {
            trainer
                .initial_alphabet
                .iter()
                .map(|&c| (c, (0, u64::MAX)))
                .collect()
        } else {
            AHashMap::new()
        };
        for (m, mut wl) in parts {
            for (c, (mask, freq)) in m {
                let e = cmap.entry(c).or_default();
                e.0 |= mask;
                e.1 = e.1.saturating_add(freq);
            }
            words.append(&mut wl);
        }
        let chars: Vec<(char, u8, u64)> = if !has_limit {
            seen.iter_mut()
                .enumerate()
                .filter_map(|(u, m)| {
                    let v = *m.get_mut();
                    (v != 0).then(|| char::from_u32(u as u32).map(|c| (c, v & 0x0F, 0)))?
                })
                .collect()
        } else {
            let mut v: Vec<_> = cmap.into_iter().map(|(c, (m, f))| (c, m, f)).collect();
            if let Some(limit) = trainer.limit_alphabet
                && v.len() > limit
            {
                v.sort_unstable_by_key(|&(c, _, f)| (Reverse(f), c as u32));
                v.truncate(limit);
            }
            v.sort_unstable_by_key(|&(c, _, _)| c as u32);
            v
        };

        let (mut w2id, mut id2w) = (
            AHashMap::with_capacity(trainer.vocab_size),
            Vec::with_capacity(trainer.vocab_size),
        );
        for t in &trainer.special_tokens {
            intern_token(&t.content, &mut w2id, &mut id2w)?;
        }

        let (mut arena, mut page_off) = (
            vec![SEP; PAGE_LEN],
            vec![0u32; (UNICODE_LEN << sh) >> PAGE_BITS],
        );
        let mut bind = |c: char, r: usize, id: u32| {
            let idx = ((c as usize) << sh) | r;
            let p = idx >> PAGE_BITS;
            if page_off[p] == 0 {
                page_off[p] = arena.len() as u32;
                arena.resize(arena.len() + PAGE_LEN, SEP);
            }
            arena[page_off[p] as usize + (idx & (PAGE_LEN - 1))] = id;
        };
        let (mut utf8, mut buf) = ([0u8; 4], String::new());
        for &(c, _, _) in &chars {
            let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
            for (r, &is_dec) in dec.iter().enumerate().take(1 << sh) {
                if !is_dec {
                    bind(c, r, id);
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
                if (mask & (1 << r)) != 0 {
                    buf.clear();
                    buf.extend([p, c.encode_utf8(&mut utf8), s]);
                    bind(c, r, intern_token(&buf, &mut w2id, &mut id2w)?.0);
                }
            }
        }

        let rm = (1 << sh) - 1;
        let lookup = |c: char, r: usize| -> u32 {
            let idx = ((c as usize) << sh) | (r & rm);
            arena[page_off[idx >> PAGE_BITS] as usize + (idx & (PAGE_LEN - 1))]
        };

        if has_limit {
            words = entries
                .par_iter()
                .enumerate()
                .filter_map(|(i, (w, wt))| {
                    let s = (*wt > 0).then(|| w.as_ref())?;
                    let n = s
                        .char_indices()
                        .filter(|&(bi, c)| lookup(c, char_role(bi, c, s.len())) != SEP)
                        .count() as u32;
                    (n >= 2).then_some((i, n, *wt))
                })
                .collect();
        }

        let mut heavy = 0;
        for i in 0..words.len() {
            if words[i].2 > 1 {
                words.swap(i, heavy);
                heavy += 1;
            }
        }
        if workers > 1 {
            words[..heavy].par_sort_unstable_by_key(|&(_, _, w)| Reverse(w));
        } else {
            words[..heavy].sort_unstable_by_key(|&(_, _, w)| Reverse(w));
        }

        let (mut runs, mut pos) = (Vec::<(u32, u64)>::new(), 1usize);
        for (_, slot, weight) in &mut words {
            let next = pos
                .checked_add(*slot as usize + 1)
                .filter(|&n| n < SPAN_TAG as usize)
                .ok_or("BPE corpus exceeds 2^31 slots")?;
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

        let mut slots = vec![SEP; pos];
        if !words.is_empty() {
            let group = words.len().div_ceil(workers * 4).max(1);
            let (mut slices, mut rest) = (Vec::new(), &mut slots[1..]);
            for (ci, wc) in words.chunks(group).enumerate() {
                let s1 = words
                    .get((ci + 1) * group)
                    .map_or(wc[0].1 as usize + rest.len(), |x| x.1 as usize);
                let (h, t) = std::mem::take(&mut rest).split_at_mut(s1 - wc[0].1 as usize);
                slices.push((wc, h));
                rest = t;
            }
            slices.into_par_iter().for_each(|(wc, out)| {
                let mut j = 0;
                for &(idx, _, _) in wc {
                    let s = entries[idx].0.as_ref();
                    for (bi, c) in s.char_indices() {
                        let id = lookup(c, char_role(bi, c, s.len()));
                        if id != SEP {
                            out[j] = id;
                            j += 1;
                        }
                    }
                    j += 1;
                }
            });
        }
        trainer.finalize_progress(progress, entries.len(), "Tokenize words");

        let target = if workers <= 1 {
            1
        } else {
            (workers * 2).min(32)
        };
        let mut cuts = vec![0];
        for k in 1..target {
            let mut x = (pos * k / target).max(cuts[cuts.len() - 1] + 1);
            while x < pos && slots[x] != SEP {
                x += 1;
            }
            if x + 1 < pos {
                cuts.push(x);
            }
        }
        cuts.push(pos);
        Ok((
            w2id,
            id2w,
            Self {
                slots,
                cuts,
                runs,
                unit_start,
                max_len: trainer.max_token_length.unwrap_or(usize::MAX),
            },
        ))
    }
}

#[inline(always)]
fn pack_pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}
#[inline(always)]
fn unpack_pair(k: u64) -> Pair {
    ((k >> 32) as u32, k as u32)
}
#[inline(always)]
fn shard_of(k: u64) -> usize {
    (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}
#[inline(always)]
fn radix_bucket(cursor: u64, val: u64) -> usize {
    (u64::BITS - (cursor ^ val).leading_zeros()) as usize
}
#[inline(always)]
fn bucket_floor(cursor: u64, b: usize) -> u64 {
    if b >= u64::BITS as usize {
        0
    } else {
        cursor & !((1u64 << b) - 1)
    }
}
#[inline(always)]
fn cm_buckets(k: u64) -> (usize, usize) {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (
        (h >> (64 - CM_BITS)) as usize,
        ((h >> 18) as usize) & (CM_LEN - 1),
    )
}
#[inline(always)]
fn bump_u8(cell: &AtomicU8, add: u8, cap: u8) {
    let mut cur = cell.load(Ordering::Relaxed);
    while cur < cap {
        match cell.compare_exchange_weak(
            cur,
            cur.saturating_add(add),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(x) => cur = x,
        }
    }
}

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (AtomicU64, Positions)>,
    inbox: Vec<Delta>,
}

pub(super) struct PairIndex {
    shards: Vec<Shard>,
    buckets: [Vec<u64>; RADIX_SLOTS],
    ready: Vec<u64>,
    cursor: u64,
    pool: Vec<StripeCollector>,
    floor: u64,
    watermark: u64,
    retain: u64,
}

impl PairIndex {
    pub(super) fn build(corpus: &Corpus, min_frequency: u64, init_wm: Option<u64>) -> Result<Self> {
        let (floor, len) = (min_frequency.max(1), corpus.slots.len());
        let wm = init_wm
            .unwrap_or(if len >= 16_000_000 {
                32
            } else if len >= 2_000_000 {
                16
            } else {
                1
            })
            .max(floor);
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let mut idx = Self {
            shards: (0..SHARDS).map(|_| Shard::default()).collect(),
            buckets: std::array::from_fn(|_| Vec::new()),
            ready: Vec::new(),
            cursor: u64::MAX,
            pool: (0..stripes)
                .map(|_| StripeCollector {
                    by_shard: (0..SHARDS).map(|_| Vec::new()).collect(),
                    ..Default::default()
                })
                .collect(),
            floor,
            watermark: wm,
            retain: wm,
        };
        idx.populate(corpus)?;
        Ok(idx)
    }

    pub(super) fn lower_to_one(&mut self, corpus: &Corpus) -> Result<bool> {
        if self.retain <= 1 {
            return Ok(false);
        }
        self.retain = 1;
        self.populate(corpus)?;
        Ok(true)
    }

    pub(super) fn advance_watermark(&mut self, corpus: &Corpus) -> Result<bool> {
        if self.watermark <= self.floor {
            return Ok(false);
        }
        self.watermark = (self.watermark >> 3).max(self.floor);
        self.retain = self.retain.min(self.watermark);
        self.populate(corpus)?;
        Ok(true)
    }

    #[inline]
    fn enqueue(&mut self, key: u64, total: u64) {
        if total < self.watermark {
            return;
        }
        if total > self.cursor {
            let b = radix_bucket(self.cursor, total);
            let (low, high) = self.buckets.split_at_mut(b);
            high[0].append(&mut self.ready);
            for slot in low {
                high[0].append(slot);
            }
            self.cursor = total;
        }
        self.buckets[radix_bucket(self.cursor, total)].push(key);
    }

    #[inline]
    fn pair_count(&self, key: u64) -> u64 {
        self.shards[shard_of(key)]
            .pairs
            .get(&key)
            .map_or(0, |v| v.0.load(Ordering::Relaxed))
    }

    #[inline]
    fn demote(&mut self, key: u64, cur: u64) {
        if cur >= self.watermark {
            self.enqueue(key, cur);
        } else if cur < self.retain {
            self.shards[shard_of(key)].pairs.remove(&key);
        }
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        let min_c = self.watermark.max(self.floor);
        loop {
            if !self.buckets[0].is_empty() {
                while let Some(key) = self.buckets[0].pop() {
                    let cur = self.pair_count(key);
                    if cur == self.cursor {
                        self.ready.push(key);
                    } else {
                        self.demote(key, cur);
                    }
                }
                self.ready.sort_unstable_by(|a, b| b.cmp(a));
                self.ready.dedup();
            }
            while let Some(&key) = self.ready.last() {
                let cur = self.pair_count(key);
                if cur == self.cursor {
                    return Some((unpack_pair(key), cur));
                }
                self.ready.pop();
                self.demote(key, cur);
            }
            let b = (1..RADIX_SLOTS).find(|&i| !self.buckets[i].is_empty())?;
            let (b_floor, mut next_cur, mut scratch) =
                (bucket_floor(self.cursor, b), 0u64, Vec::new());
            for key in std::mem::take(&mut self.buckets[b]) {
                let cur = self.pair_count(key);
                if cur < min_c {
                    if cur < self.retain {
                        self.shards[shard_of(key)].pairs.remove(&key);
                    }
                } else if cur < b_floor {
                    self.buckets[radix_bucket(self.cursor, cur)].push(key);
                } else {
                    next_cur = next_cur.max(cur);
                    scratch.push((key, cur));
                }
            }
            if !scratch.is_empty() {
                self.cursor = next_cur;
                for (key, cur) in scratch {
                    self.buckets[radix_bucket(next_cur, cur)].push(key);
                }
            }
        }
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let key = self.ready.pop().unwrap();
        let (_, pos) = self.shards[shard_of(key)].pairs.remove(&key).unwrap();
        (unpack_pair(key), pos)
    }

    pub(super) fn retire(self) {
        if rayon::current_num_threads() > 1 {
            self.shards.into_par_iter().for_each(drop);
        }
    }

    fn populate(&mut self, corpus: &Corpus) -> Result<()> {
        for sh in &mut self.shards {
            sh.pairs.clear();
        }
        self.ready.clear();
        for b in &mut self.buckets {
            b.clear();
        }
        self.cursor = u64::MAX;
        if corpus.slots.len() <= 2 {
            return Ok(());
        }
        let (cuts, wm_u8, n) = (
            &corpus.cuts,
            self.retain.min(255) as u8,
            corpus.cuts.len() - 1,
        );
        let use_cm = wm_u8 >= 2 && corpus.slots.len() >= 500_000;
        let cm: Vec<AtomicU8> = (0..if use_cm { CM_LEN } else { 0 })
            .map(|_| AtomicU8::new(0))
            .collect();
        if use_cm {
            (0..n).into_par_iter().for_each(|si| {
                let _ = corpus.scan_live(
                    &corpus.slots[cuts[si]..cuts[si + 1]],
                    cuts[si],
                    |l, r, _, wt| {
                        let (h1, h2) = cm_buckets(pack_pair(l, r));
                        let add = wt.min(255) as u8;
                        bump_u8(&cm[h1], add, wm_u8);
                        if h2 != h1 {
                            bump_u8(&cm[h2], add, wm_u8);
                        }
                        Ok(())
                    },
                );
            });
        }
        let min_emit = if n == 1 { self.retain } else { 1 };
        self.pool[..n]
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(si, col)| -> Result<()> {
                let mut entries = Vec::<(u64, u64, Positions)>::with_capacity(4096);
                let mut sparse = AHashMap::<u64, u32>::with_capacity(16384);
                corpus.scan_live(
                    &corpus.slots[cuts[si]..cuts[si + 1]],
                    cuts[si],
                    |l, r, pos, wt| {
                        let key = pack_pair(l, r);
                        if use_cm {
                            let (h1, h2) = cm_buckets(key);
                            if cm[h1].load(Ordering::Relaxed) < wm_u8
                                || cm[h2].load(Ordering::Relaxed) < wm_u8
                            {
                                return Ok(());
                            }
                        }
                        let ei = *sparse.entry(key).or_insert_with(|| {
                            entries.push((key, 0, Positions::default()));
                            (entries.len() - 1) as u32
                        }) as usize;
                        entries[ei].1 = entries[ei]
                            .1
                            .checked_add(wt)
                            .ok_or("BPE pair count exceeds u64")?;
                        entries[ei].2.push(pos);
                        Ok(())
                    },
                )?;
                for (key, count, pb) in entries {
                    if count >= min_emit {
                        col.emit(
                            key,
                            i64::try_from(count).map_err(|_| "BPE pair count exceeds i64")?,
                            pb,
                        );
                    }
                }
                Ok(())
            })?;
        self.commit_pool(n)
    }

    pub(super) fn apply_rules(
        &mut self,
        corpus: &mut Corpus,
        vocab_len: usize,
        rules: &[(Pair, u32, Positions)],
    ) -> Result<()> {
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let parallel =
            rayon::current_num_threads() > 1 && total_occ >= PARALLEL_OCC && corpus.cuts.len() > 2;
        let min_born = if parallel { 1 } else { self.retain };
        let min_new_id = if rules.len() == 1 {
            u32::MAX
        } else {
            rules[0].1
        };
        let (shards, runs, unit_start, max_len) = (
            &self.shards,
            &corpus.runs,
            corpus.unit_start,
            corpus.max_len,
        );
        let step = |s: &mut [u32], base: usize, col: &mut StripeCollector| {
            col.map.resize(vocab_len * 2, u32::MAX);
            let (lo, hi) = (base as u32, (base + s.len()) as u32);
            for &(pair, id, ref pos) in rules {
                merge_stripe(
                    s,
                    base,
                    (runs, unit_start, max_len, min_born, min_new_id, shards),
                    (pair, id),
                    pos.range(lo, hi),
                    col,
                );
            }
        };
        let active = if !parallel {
            step(&mut corpus.slots, 0, &mut self.pool[0]);
            1
        } else {
            let (mut slices, mut rest) = (
                Vec::with_capacity(corpus.cuts.len() - 1),
                corpus.slots.as_mut_slice(),
            );
            for w in corpus.cuts.windows(2) {
                let (h, t) = std::mem::take(&mut rest).split_at_mut(w[1] - w[0]);
                slices.push((w[0], h));
                rest = t;
            }
            let n = slices.len();
            slices
                .into_par_iter()
                .zip(&mut self.pool[..n])
                .for_each(|((b, s), col)| step(s, b, col));
            n
        };
        self.commit_pool(active)
    }

    fn commit_pool(&mut self, active: usize) -> Result<()> {
        let mut mask = 0u64;
        for part in &mut self.pool[..active] {
            let mut m = std::mem::take(&mut part.mask);
            mask |= m;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                self.shards[s].inbox.append(&mut part.by_shard[s]);
            }
        }
        if mask == 0 {
            return Ok(());
        }
        let wm = self.retain;
        if active > 1 && mask.count_ones() > 8 {
            for list in self
                .shards
                .par_iter_mut()
                .map(|sh| sh.commit(wm))
                .collect::<Result<Vec<_>>>()?
            {
                for (k, t) in list {
                    self.enqueue(k, t);
                }
            }
        } else {
            while mask != 0 {
                let s = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                for (k, t) in self.shards[s].commit(wm)? {
                    self.enqueue(k, t);
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct StripeCollector {
    map: Vec<u32>,
    groups: Vec<(u32, u64, u64, Positions)>,
    mask: u64,
    by_shard: Vec<Vec<Delta>>,
}

impl StripeCollector {
    #[inline(always)]
    fn emit(&mut self, k: u64, d: i64, p: Positions) {
        let s = shard_of(k);
        self.mask |= 1 << s;
        self.by_shard[s].push((k, d, p));
    }

    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, w: u64, born_pos: Option<u32>) {
        let tag = (nbr << 1) | (side as u32);
        let slot = &mut self.map[tag as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push((tag, 0, 0, Positions::default()));
        }
        let g = &mut self.groups[*slot as usize];
        g.1 += w;
        if let Some(p) = born_pos {
            g.2 += w;
            g.3.push(p);
        }
    }
}

#[inline(always)]
fn prefetch_slot(ptr: *const u32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

type MergeEnv<'a> = (&'a [(u32, u64)], u32, usize, u64, u32, &'a [Shard]);

fn merge_stripe(
    tok: &mut [u32],
    base: usize,
    (runs, unit_start, max_len, min_born, min_new_id, shards): MergeEnv<'_>,
    ((a, b), id): (Pair, u32),
    occ: &[u32],
    col: &mut StripeCollector,
) {
    let (bound, mut min_pos, mut run_end, mut wt) = ((base + tok.len()) as u32, 0usize, 0u32, 1u64);
    for (j, &gp) in occ.iter().enumerate() {
        if let Some(&fgp) = occ.get(j + 16) {
            prefetch_slot(tok.as_ptr().wrapping_add(fgp as usize - base));
        }
        let p = gp as usize - base;
        if p < min_pos || (tok[p] & !MULTI_TAG) != a {
            continue;
        }
        let sa = if (tok[p] & MULTI_TAG) == 0 {
            1
        } else {
            (tok[p + 1] & !SPAN_TAG) as usize
        };
        let q = p + sa;
        let Some(&vb) = tok.get(q) else { continue };
        if (vb & !MULTI_TAG) != b {
            continue;
        }
        let sb = if (vb & MULTI_TAG) == 0 {
            1
        } else {
            (tok[q + 1] & !SPAN_TAG) as usize
        };
        let (sid, after) = (sa + sb, q + sb);
        if sid > 2 && sid >= max_len {
            continue;
        }
        min_pos = after;
        if gp >= run_end {
            (wt, run_end) = run_at(runs, unit_start, gp, bound);
        }
        let vl = tok[p - 1];
        if vl != SEP {
            let (l, ls) = if (vl & SPAN_TAG) == 0 {
                (vl, 1)
            } else {
                let s = (vl & !SPAN_TAG) as usize;
                (tok[p - s] & ID_MASK, s)
            };
            if ls + sa <= 2 || ls + sa < max_len {
                col.record(0, l, wt, (ls + sid < max_len).then_some(gp - ls as u32));
            }
        }
        let vr = tok.get(after).copied().unwrap_or(SEP);
        if vr != SEP {
            let (r, rs) = (
                vr & ID_MASK,
                if (vr & MULTI_TAG) == 0 {
                    1
                } else {
                    (tok[after + 1] & !SPAN_TAG) as usize
                },
            );
            if sb + rs <= 2 || sb + rs < max_len {
                col.record(1, r, wt, (sid + rs < max_len).then_some(gp));
            }
        }
        let sid_tag = (sid as u32) | SPAN_TAG;
        tok[p] = id | MULTI_TAG;
        tok[q] = SPAN_TAG;
        tok[p + 1] = sid_tag;
        tok[after - 1] = sid_tag;
    }
    let mut taken = std::mem::take(&mut col.groups);
    for (tag, rem_w, born_w, pos) in taken.drain(..) {
        col.map[tag as usize] = u32::MAX;
        let (side, nbr) = (tag & 1, tag >> 1);
        let (x, y) = if side == 0 { (nbr, a) } else { (b, nbr) };
        if rem_w != 0 && (x, y) != (a, b) {
            let k = pack_pair(x, y);
            if x == id || y == id || x >= min_new_id || y >= min_new_id {
                col.emit(k, -(rem_w as i64), Positions::default());
            } else if let Some((cnt, _)) = shards[shard_of(k)].pairs.get(&k) {
                cnt.fetch_sub(rem_w, Ordering::Relaxed);
            }
        }
        if pos.len() != 0 && born_w >= min_born {
            let (u, v) = if side == 0 { (nbr, id) } else { (id, nbr) };
            col.emit(pack_pair(u, v), born_w as i64, pos);
        }
    }
    col.groups = taken;
}

impl Shard {
    fn commit(&mut self, watermark: u64) -> Result<Vec<(u64, u64)>> {
        let n = self.inbox.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > 1 {
            self.inbox.sort_by_key(|d| d.0);
        }
        let (mut out, mut parts, mut i) = (Vec::new(), Vec::new(), 0);
        while i < n {
            let key = self.inbox[i].0;
            let mut signed = 0i128;
            while i < n && self.inbox[i].0 == key {
                signed += i128::from(self.inbox[i].1);
                let p = std::mem::take(&mut self.inbox[i].2);
                if p.len() > 0 {
                    parts.push(p);
                }
                i += 1;
            }
            if let Some((cnt, old_pos)) = self.pairs.get_mut(&key) {
                let prev = cnt.load(Ordering::Relaxed);
                let next = i128::from(prev) + signed;
                if next < i128::from(watermark) {
                    self.pairs.remove(&key);
                } else {
                    let total = u64::try_from(next).map_err(|_| "BPE pair count exceeds u64")?;
                    cnt.store(total, Ordering::Relaxed);
                    if !parts.is_empty() {
                        let added = Positions::concat(&mut parts);
                        *old_pos = Positions::merge(std::mem::take(old_pos), added);
                    }
                    if total > prev {
                        out.push((key, total));
                    }
                }
            } else if signed >= i128::from(watermark) && !parts.is_empty() {
                let total = u64::try_from(signed).map_err(|_| "BPE pair count exceeds u64")?;
                self.pairs
                    .insert(key, (AtomicU64::new(total), Positions::concat(&mut parts)));
                out.push((key, total));
            }
            parts.clear();
        }
        self.inbox.clear();
        Ok(out)
    }
}
