//! Safe, deterministic Strict BPE training engine.
//!
//! # Core Invariants
//!
//! 1. **Four-slot in-place token boundary encoding (`Corpus::slots`)**:
//!    Words are laid out contiguously in a single `Vec<u32>` separated by [`SEP`] (`ID_MASK`).
//!    Initial single-character tokens store their 30-bit `id < SEP` directly (`MULTI_TAG == 0`).
//!    Merging adjacent tokens at `[p .. p + sa]` and `[q .. q + sb]` (`sid = sa + sb >= 2`) into
//!    `new_id` overwrites up to four slots in place:
//!    - `slots[p] = new_id | MULTI_TAG` (head token ID + multi-char marker),
//!    - `slots[p + 1] = (sid as u32) | SPAN_TAG` (forward span in `O(1)`),
//!    - `slots[q] = SPAN_TAG` (clears old right-hand head when `sa > 1`),
//!    - `slots[p + sid - 1] = (sid as u32) | SPAN_TAG` (backward neighbor span in `O(1)`).
//!
//!    Every interior slot `[p + 1 .. p + sid]` has bit 31 ([`SPAN_TAG`]) set, so stale occurrence
//!    indices in [`PairIndex`] fail `(slots[p] & !MULTI_TAG) == expected_id` in `O(1)` without
//!    eager position deletion.
//!
//! 2. **`max_token_length` compatibility**:
//!    Initial 1+1 character pairs (`span_sum == 2`) are always counted (`<= 2 || < max_len`),
//!    whereas merged pairs require `span_sum < max_len`, matching `Word::merge`.
//!
//! 3. **Octave-partitioned 64-bit monotone radix queue (`PairIndex`)**:
//!    Inactive pair keys rest in `octaves[floor(log2(count))]`; the highest non-empty octave
//!    activates into `radix[64 - clz(cursor ^ count)]` under monotonically non-increasing `cursor`.
//!    Exact hits in `radix[0]` sort into `ready` to break frequency ties by ascending [`Pair`];
//!    stale entries demote lazily upon inspection.
//!
//! 4. **Volume- and combinatorial-bounded upper watermark**:
//!    `PairIndex` admits pairs at or above an adaptive `watermark` derived from `init_vocab^2` and
//!    corpus pair volume (with two-hash `AtomicU8` Count-Min prefiltering on large alphabets, zero
//!    false negatives for `count >= watermark`), stepping `watermark >>= 3` down to `min_frequency`
//!    whenever needed and backfilling rare string-collision token IDs on demand.
#![forbid(unsafe_code)]

use super::{BpeTrainer, BpeTrainerError, intern_token};
use crate::progress::ProgressBar;
use ahash::{AHashMap, RandomState};
use compact_str::CompactString;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

/// Bit 31: marks interior/tail span slots of multi-character tokens (never matches a valid ID).
const SPAN_TAG: u32 = 1 << 31;
/// Bit 30: marks the head slot of a merged token whose character span is stored at `p + 1`.
const MULTI_TAG: u32 = 1 << 30;
/// Low 30-bit mask for token IDs (`0 .. SEP`).
const ID_MASK: u32 = !0 >> 2;
/// Word-boundary sentinel (`2^30 - 1`) separating words in [`Corpus::slots`].
pub(super) const SEP: u32 = ID_MASK;

const BITS: usize = u64::BITS as usize;
const UNICODE_LEN: usize = char::MAX as usize + 1;
const PAGE_BITS: usize = u8::BITS as usize;
const PAGE_LEN: usize = 1 << PAGE_BITS;
/// Role bit flagging characters explicitly requested via `BpeTrainer::initial_alphabet`.
const INIT_ALPHA_BIT: u8 = 0x80;

pub(super) type Positions = Vec<u32>;
type CountMap = AHashMap<CompactString, u64>;
type CharLookup = (PageMap<u32>, usize);
type FlatDelta = (u64, i64, u32, u32, u16);

pub(super) fn count_feed<I, S, F>(iterator: I, process: &F) -> Result<CountMap>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
    F: Fn(&str) -> Result<Vec<String>> + Sync,
{
    let add = |m: &mut CountMap, w: String| match m.get_mut(w.as_str()) {
        Some(c) => {
            *c += 1;
            false
        }
        None => m.insert(CompactString::new(&w), 1).is_none(),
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
    let shards: [Mutex<CountMap>; BITS] =
        std::array::from_fn(|_| Mutex::new(CountMap::with_hasher(hasher.clone())));
    let flush = |local: &mut CountMap, out: &mut [Vec<(CompactString, u64)>; BITS]| {
        for (w, c) in local.drain() {
            out[(hasher.hash_one(w.as_str()) as usize) & (BITS - 1)].push((w, c));
        }
        for (sh, b) in shards.iter().zip(out).filter(|(_, b)| !b.is_empty()) {
            let mut m = sh.lock().unwrap();
            for (w, c) in b.drain(..) {
                *m.entry(w).or_default() += c;
            }
        }
    };
    let (mut iter, mut warm) = (iterator.fuse(), workers);
    let init = || {
        (
            CountMap::with_hasher(hasher.clone()),
            [const { Vec::new() }; BITS],
        )
    };
    std::iter::from_fn(|| {
        let take = if warm > 0 { 1 } else { 1024 };
        warm = warm.saturating_sub(1);
        let batch: Vec<_> = iter.by_ref().take(take).collect();
        (!batch.is_empty()).then_some(batch)
    })
    .par_bridge()
    .try_fold(init, |(mut local, mut out), batch| -> Result<_> {
        for seq in batch {
            for w in process(seq.as_ref())? {
                if add(&mut local, w) && local.len() >= 32_768 {
                    flush(&mut local, &mut out);
                }
            }
        }
        Ok((local, out))
    })
    .try_for_each(|res| -> Result<()> {
        let (mut local, mut out) = res?;
        if !local.is_empty() {
            flush(&mut local, &mut out);
        }
        Ok(())
    })?;
    let mut maps = shards.map(|m| m.into_inner().unwrap());
    let mut out = std::mem::take(&mut maps[0]);
    out.reserve(maps[1..].iter().map(|m| m.len()).sum());
    for m in &mut maps[1..] {
        out.extend(std::mem::take(m));
    }
    Ok(out)
}

#[inline(always)]
fn slice_range(s: &[u32], lo: u32, hi: u32) -> &[u32] {
    let a = s.partition_point(|&p| p < lo);
    &s[a..a + s[a..].partition_point(|&p| p < hi)]
}

#[inline(always)]
fn span_at(tok: &[u32], i: usize) -> usize {
    if (tok[i] & MULTI_TAG) == 0 {
        1
    } else {
        (tok[i + 1] & !SPAN_TAG) as usize
    }
}

#[inline(always)]
fn span_ok(sum: usize, max_len: usize) -> bool {
    sum <= 2 || sum < max_len
}

#[inline(always)]
fn advance_run(
    runs: &[(u32, u64)],
    idx: &mut usize,
    unit_start: u32,
    pos: u32,
    bound: u32,
) -> (u64, u32) {
    if pos >= unit_start {
        return (1, bound);
    }
    let rem = &runs[*idx..];
    *idx += if rem.get(1).is_none_or(|r| pos < r.0) {
        0
    } else if rem.get(2).is_none_or(|r| pos < r.0) {
        1
    } else {
        rem.partition_point(|&(s, _)| s <= pos) - 1
    };
    (runs[*idx].1, runs.get(*idx + 1).map_or(unit_start, |r| r.0))
}

#[inline(always)]
fn char_role(bi: usize, c: char, end: usize) -> usize {
    usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1)
}

struct PageMap<T> {
    page_off: Vec<u32>,
    dirty: Vec<u32>,
    arena: Vec<T>,
    init: T,
}

impl<T: Copy> PageMap<T> {
    fn new(max_idx: usize, init: T) -> Self {
        Self {
            page_off: vec![0; max_idx >> PAGE_BITS],
            dirty: Vec::new(),
            arena: vec![init; PAGE_LEN],
            init,
        }
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> T {
        self.arena[self.page_off[idx >> PAGE_BITS] as usize + (idx & (PAGE_LEN - 1))]
    }

    #[inline(always)]
    fn entry_mut(&mut self, idx: usize) -> &mut T {
        let p = idx >> PAGE_BITS;
        if self.page_off[p] == 0 {
            self.page_off[p] = self.arena.len() as u32;
            self.dirty.push(p as u32);
            self.arena.resize(self.arena.len() + PAGE_LEN, self.init);
        }
        &mut self.arena[self.page_off[p] as usize + (idx & (PAGE_LEN - 1))]
    }

    fn for_each(&self, mut f: impl FnMut(usize, T)) {
        for &p in &self.dirty {
            let src = self.page_off[p as usize] as usize;
            let base = (p as usize) << PAGE_BITS;
            for (i, &v) in self.arena[src..src + PAGE_LEN].iter().enumerate() {
                f(base + i, v);
            }
        }
    }
}

#[inline(always)]
fn lookup_char(&(ref map, shift): &CharLookup, c: char, bi: usize, end: usize) -> u32 {
    let role = if shift == 0 { 0 } else { char_role(bi, c, end) };
    map.get(((c as usize) << shift) | role)
}

fn intern_initial_vocab(
    trainer: &BpeTrainer,
    pre: &str,
    suf: &str,
    chars: &[(char, u8, u64)],
) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, CharLookup)> {
    let has_affix = !pre.is_empty() || !suf.is_empty();
    let shift = if has_affix { 2 } else { 0 };
    let decorated = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
    let affixes = [("", ""), (pre, ""), ("", suf), (pre, suf)];
    let mut w2id = AHashMap::with_capacity(trainer.vocab_size);
    let mut id2w = Vec::with_capacity(trainer.vocab_size);
    for t in &trainer.special_tokens {
        intern_token(&t.content, &mut w2id, &mut id2w)?;
    }
    let mut map = PageMap::new(UNICODE_LEN << shift, SEP);
    let (mut utf8, mut buf) = ([0u8; 4], String::new());
    for &(c, _, _) in chars {
        let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
        for (role, &is_dec) in decorated.iter().enumerate().take(1 << shift) {
            if !is_dec {
                *map.entry_mut(((c as usize) << shift) | role) = id;
            }
        }
    }
    for (role, _) in decorated.iter().enumerate().skip(1).filter(|&(_, &d)| d) {
        for &(c, mask, _) in chars {
            if (mask & (1 << role)) != 0 {
                buf.clear();
                buf.extend([affixes[role].0, c.encode_utf8(&mut utf8), affixes[role].1]);
                *map.entry_mut(((c as usize) << shift) | role) =
                    intern_token(&buf, &mut w2id, &mut id2w)?.0;
            }
        }
    }
    Ok((w2id, id2w, (map, shift)))
}

pub(super) struct Corpus {
    slots: Vec<u32>,
    cuts: Vec<usize>,
    runs: Vec<(u32, u64)>,
    unit_start: u32,
    pair_volume: u64,
    max_len: usize,
}

impl Corpus {
    fn scan_live(
        &self,
        slice: &[u32],
        start: usize,
        mut visit: impl FnMut(u32, u32, u32, u64) -> Result<()>,
    ) -> Result<()> {
        let (bound, mut r_idx, mut run_end, mut wt) = ((start + slice.len()) as u32, 0, 0u32, 1u64);
        let (mut prev, mut prev_p, mut prev_s, mut i) = (SEP, 0usize, 0usize, 1usize);
        while i < slice.len() {
            let v = slice[i];
            if v == SEP {
                prev = SEP;
                i += 1;
                continue;
            }
            let (cur, s) = (v & ID_MASK, span_at(slice, i));
            if prev != SEP && span_ok(prev_s + s, self.max_len) {
                let gp = (start + prev_p) as u32;
                if gp >= run_end {
                    (wt, run_end) = advance_run(&self.runs, &mut r_idx, self.unit_start, gp, bound);
                }
                visit(prev, cur, gp, wt)?;
            }
            (prev, prev_p, prev_s, i) = (cur, i, s, i + s);
        }
        Ok(())
    }

    pub(super) fn build(
        trainer: &BpeTrainer,
        mut words: Vec<(&str, u32, u64)>,
        progress: &Option<ProgressBar>,
    ) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, Self)> {
        let total_words = words.len();
        let pre = trainer.continuing_subword_prefix.as_deref().unwrap_or("");
        let suf = trainer.end_of_word_suffix.as_deref().unwrap_or("");
        let has_affix = !pre.is_empty() || !suf.is_empty();
        let workers = rayon::current_num_threads().max(1);
        trainer.update_progress(progress, total_words, "Tokenize words");

        let chunk = words.len().div_ceil(workers * 4).max(64);
        let parts: Vec<_> = words
            .par_chunks_mut(chunk)
            .with_max_len(1)
            .map(|slice| {
                let mut ct = PageMap::new(UNICODE_LEN, (0u8, 0u64));
                for (s, len_out, wt) in slice.iter_mut() {
                    let mut n = 0usize;
                    for (bi, c) in s.char_indices() {
                        let role = usize::from(has_affix) * char_role(bi, c, s.len());
                        let e = ct.entry_mut(c as usize);
                        e.0 |= 1u8 << role;
                        e.1 = e.1.saturating_add(*wt);
                        n += 1;
                    }
                    *len_out = u32::try_from(n).unwrap_or(u32::MAX);
                }
                if let Some(p) = progress {
                    p.inc(slice.len() as u64);
                }
                ct
            })
            .collect();

        let mut base_ct = PageMap::new(UNICODE_LEN, (0u8, 0u64));
        for &c in &trainer.initial_alphabet {
            base_ct.entry_mut(c as usize).0 |= INIT_ALPHA_BIT;
        }
        for ct in parts {
            ct.for_each(|idx, (m, f)| {
                if m != 0 || f != 0 {
                    let e = base_ct.entry_mut(idx);
                    e.0 |= m;
                    e.1 = e.1.saturating_add(f);
                }
            });
        }
        base_ct.dirty.sort_unstable();
        let mut chars = Vec::with_capacity(base_ct.dirty.len() * 16);
        base_ct.for_each(|idx, (m, f)| {
            if (m != 0 || f != 0)
                && let Some(c) = char::from_u32(idx as u32)
            {
                chars.push((c, m, f));
            }
        });
        let truncated = trainer.limit_alphabet.is_some_and(|lim| chars.len() > lim);
        if let Some(lim) = trainer.limit_alphabet.filter(|_| truncated) {
            if lim > 0 {
                chars.select_nth_unstable_by_key(lim - 1, |&(c, m, f)| {
                    let init = (m & INIT_ALPHA_BIT) != 0;
                    (!init, Reverse(if init { 0 } else { f }), c as u32)
                });
            }
            chars.truncate(lim);
            chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
        }
        let (w2id, id2w, lookup) = intern_initial_vocab(trainer, pre, suf, &chars)?;

        if truncated {
            let keep = |s: &str| {
                s.char_indices()
                    .filter(|&(b, c)| lookup_char(&lookup, c, b, s.len()) != SEP)
                    .count()
            };
            words
                .par_iter_mut()
                .with_min_len(256)
                .for_each(|(s, n, wt)| {
                    if *wt > 0 && *n >= 2 {
                        *n = u32::try_from(keep(s)).unwrap_or(u32::MAX);
                    }
                });
        }
        words.retain(|&(_, n, wt)| wt > 0 && n >= 2);
        let mut heavy = 0;
        for i in 0..words.len() {
            if words[i].2 > 1 {
                words.swap(heavy, i);
                heavy += 1;
            }
        }
        words[..heavy].par_sort_unstable_by_key(|w| Reverse(w.2));

        let (mut runs, mut pos, mut pair_volume) = (Vec::<(u32, u64)>::new(), 1usize, 0u64);
        for (i, w) in words.iter_mut().enumerate() {
            let n = w.1 as usize;
            let next = pos
                .checked_add(n + 1)
                .filter(|&x| x < SPAN_TAG as usize)
                .ok_or(BpeTrainerError::CorpusTooLarge)?;
            pair_volume = pair_volume.saturating_add(((n - 1) as u64).saturating_mul(w.2));
            if i < heavy && runs.last().map(|r| r.1) != Some(w.2) {
                runs.push((pos as u32, w.2));
            }
            (w.1, pos) = (pos as u32, next);
        }
        let unit_start = words.get(heavy).map_or(pos as u32, |w| w.1);
        if runs.is_empty() {
            runs.push((0, 0));
        }

        let mut slots = vec![0u32; pos];
        slots[0] = SEP;
        if !words.is_empty() {
            let group = words.len().div_ceil(workers * 4).max(64);
            let (mut slices, mut rest) = (Vec::new(), &mut slots[1..]);
            for (i, wc) in words.chunks(group).enumerate() {
                let end = words.get((i + 1) * group).map_or(pos as u32, |x| x.1);
                let (h, t) = rest.split_at_mut((end - wc[0].1) as usize);
                slices.push((wc, h));
                rest = t;
            }
            slices
                .into_par_iter()
                .with_max_len(1)
                .for_each(|(wc, out)| {
                    let mut j = 0;
                    for &(s, _, _) in wc {
                        for (bi, c) in s.char_indices() {
                            let id = lookup_char(&lookup, c, bi, s.len());
                            if id != SEP {
                                out[j] = id;
                                j += 1;
                            }
                        }
                        out[j] = SEP;
                        j += 1;
                    }
                });
        }
        drop(words);
        trainer.finalize_progress(progress, total_words, "Tokenize words");

        let cap = (pos >> 15).clamp(1, u16::MAX as usize);
        let target = if workers > 1 {
            (workers * 2).min(cap)
        } else {
            1
        };
        let mut cuts = vec![0];
        for k in 1..target {
            let mut x = (pos * k / target).max(*cuts.last().unwrap() + 1);
            while x < pos && slots[x] != SEP {
                x += 1;
            }
            if x < pos {
                cuts.push(x);
            }
        }
        if *cuts.last().unwrap() < pos {
            cuts.push(pos);
        }
        let max_len = trainer.max_token_length.unwrap_or(usize::MAX);
        let corpus = Self {
            slots,
            cuts,
            runs,
            unit_start,
            pair_volume,
            max_len,
        };
        Ok((w2id, id2w, corpus))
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
fn oct_of(val: u64) -> usize {
    (u64::BITS - 1 - val.leading_zeros()) as usize
}

#[inline(always)]
fn radix_bucket(cursor: u64, val: u64) -> usize {
    (u64::BITS - (cursor ^ val).leading_zeros()) as usize
}

#[inline(always)]
fn cm_buckets(k: u64, mask: usize) -> (usize, usize) {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (((h >> 32) as usize) & mask, ((h >> 13) as usize) & mask)
}

#[inline(always)]
fn bump_u8(cell: &AtomicU8, add: u8, cap: u8) {
    let _ = cell.fetch_update(Relaxed, Relaxed, |c| {
        (c < cap).then(|| c.saturating_add(add))
    });
}

#[inline(always)]
fn max_pair_bound(init_vocab: u32, slots_len: usize) -> usize {
    (init_vocab as usize)
        .saturating_mul(init_vocab as usize)
        .min(slots_len)
}

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (AtomicU64, Positions)>,
    inbox: Vec<FlatDelta>,
    out: Vec<(u64, u64)>,
}

/// Sharded inverted pair index coupled with an octave-partitioned 64-bit monotone radix queue.
#[derive(Default)]
pub(super) struct PairIndex {
    shards: Vec<Shard>,
    octaves: Vec<Vec<u64>>,
    radix: Vec<Vec<u64>>,
    ready: Vec<u64>,
    scratch: Vec<(u64, u64)>,
    cursor: u64,
    pool: Vec<StripeCollector>,
    init_vocab: u32,
    floor: u64,
    watermark: u64,
}

impl PairIndex {
    pub(super) fn build(
        corpus: &Corpus,
        init_vocab: u32,
        budget: usize,
        min_frequency: u64,
        init_wm: Option<u64>,
        total_words: usize,
        progress: &Option<ProgressBar>,
    ) -> Result<Self> {
        let floor = min_frequency.max(1);
        let max_pairs = max_pair_bound(init_vocab, corpus.slots.len());
        let comb_wm = if max_pairs <= budget.saturating_mul(16) {
            floor
        } else {
            ((max_pairs / budget.max(1).saturating_mul(8)) as u64).clamp(floor, BITS as u64)
        };
        let vol_wm = if budget == 0 {
            floor
        } else {
            (corpus.pair_volume / (budget as u64).saturating_mul(256))
                .min((corpus.slots.len() >> 11) as u64)
        };
        let wm = init_wm.unwrap_or(comb_wm.max(vol_wm)).max(floor);
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let pool = (0..stripes)
            .map(|i| StripeCollector::new(i as u16))
            .collect();
        let mut idx = Self {
            shards: (0..BITS).map(|_| Shard::default()).collect(),
            octaves: vec![Vec::new(); BITS],
            radix: vec![Vec::new(); BITS],
            pool,
            init_vocab,
            floor,
            watermark: wm,
            ..Default::default()
        };
        idx.scan_corpus(corpus, None, total_words, progress)?;
        Ok(idx)
    }

    pub(super) fn advance_watermark(&mut self, corpus: &Corpus) -> Result<bool> {
        if self.watermark <= self.floor {
            return Ok(false);
        }
        self.watermark = (self.watermark >> 3).max(self.floor);
        self.scan_corpus(corpus, None, 0, &None)?;
        Ok(true)
    }

    #[inline]
    fn enqueue(&mut self, key: u64, total: u64) {
        if total < self.watermark {
            return;
        }
        if self.cursor > 0 && total > self.cursor {
            let ao = oct_of(self.cursor);
            self.octaves[ao].append(&mut self.ready);
            for slot in &mut self.radix[..=ao] {
                self.octaves[ao].append(slot);
            }
            self.cursor = 0;
        }
        let oct = oct_of(total);
        if self.cursor == 0 || oct < oct_of(self.cursor) {
            self.octaves[oct].push(key);
        } else {
            self.radix[radix_bucket(self.cursor, total)].push(key);
        }
    }

    #[inline]
    fn pair_count(&self, k: u64) -> u64 {
        self.shards[shard_of(k)]
            .pairs
            .get(&k)
            .map_or(0, |v| v.0.load(Relaxed))
    }

    #[inline]
    fn demote(&mut self, key: u64, cur: u64) {
        if cur >= self.watermark {
            self.enqueue(key, cur);
        } else {
            self.shards[shard_of(key)].pairs.remove(&key);
        }
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        loop {
            if self.cursor > 0 {
                if !self.radix[0].is_empty() {
                    while let Some(key) = self.radix[0].pop() {
                        let cur = self.pair_count(key);
                        if cur == self.cursor {
                            self.ready.push(key);
                        } else {
                            self.demote(key, cur);
                        }
                    }
                    // Sort descending so `.last()` / `.pop()` yields the lexicographically smallest Pair.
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
            }
            let (batch, target_oct, floor_c) = if self.cursor > 0
                && let ao = oct_of(self.cursor)
                && let Some(b) = (1..=ao).find(|&i| !self.radix[i].is_empty())
            {
                let mask = !((1u64 << b) - 1);
                (std::mem::take(&mut self.radix[b]), ao, self.cursor & mask)
            } else {
                self.cursor = 0;
                let oct = (0..BITS).rev().find(|&o| !self.octaves[o].is_empty())?;
                (std::mem::take(&mut self.octaves[oct]), oct, 1u64 << oct)
            };
            self.scratch.clear();
            let mut next_cur = 0u64;
            for key in batch {
                let cur = self.pair_count(key);
                if cur < self.watermark {
                    self.shards[shard_of(key)].pairs.remove(&key);
                } else if oct_of(cur) != target_oct {
                    self.octaves[oct_of(cur)].push(key);
                } else if cur < floor_c {
                    self.radix[radix_bucket(self.cursor, cur)].push(key);
                } else {
                    next_cur = next_cur.max(cur);
                    self.scratch.push((key, cur));
                }
            }
            if !self.scratch.is_empty() {
                self.cursor = next_cur;
                for &(key, cur) in &self.scratch {
                    self.radix[radix_bucket(next_cur, cur)].push(key);
                }
            }
        }
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let key = self.ready.pop().unwrap();
        let (_, mut pos) = self.shards[shard_of(key)].pairs.remove(&key).unwrap();
        if !pos.is_sorted() {
            pos.sort_unstable();
        }
        pos.dedup();
        (unpack_pair(key), pos)
    }

    pub(super) fn retire(self) {
        if rayon::current_num_threads() > 1 {
            self.shards.into_par_iter().for_each(drop);
        }
    }

    fn scan_corpus(
        &mut self,
        corpus: &Corpus,
        only: Option<u32>,
        total_words: usize,
        progress: &Option<ProgressBar>,
    ) -> Result<()> {
        if let Some(cid) = only {
            for sh in &mut self.shards {
                sh.pairs
                    .retain(|&k, _| unpack_pair(k).0 != cid && unpack_pair(k).1 != cid);
            }
        } else {
            for sh in &mut self.shards {
                sh.pairs.clear();
            }
            self.ready.clear();
            for s in self.radix.iter_mut().chain(&mut self.octaves) {
                s.clear();
            }
            self.cursor = 0;
            if corpus.slots.len() <= 2 {
                return Ok(());
            }
        }
        let (cuts, wm, wm_u8) = (&corpus.cuts, self.watermark, self.watermark.min(255) as u8);
        let n = cuts.len() - 1;
        let max_pairs = max_pair_bound(self.init_vocab, corpus.slots.len());
        let cm_len = if only.is_none() && wm_u8 >= 2 && max_pairs > 65_536 {
            (max_pairs * 2).next_power_of_two().min(1 << 23)
        } else {
            0
        };
        let cm_mask = cm_len.saturating_sub(1);
        let cm: Vec<AtomicU8> = (0..cm_len).map(|_| AtomicU8::new(0)).collect();
        if cm_len > 0 {
            (0..n).into_par_iter().with_max_len(1).for_each(|si| {
                let _ = corpus.scan_live(
                    &corpus.slots[cuts[si]..cuts[si + 1]],
                    cuts[si],
                    |l, r, _, wt| {
                        let ((h1, h2), add) =
                            (cm_buckets(pack_pair(l, r), cm_mask), wt.min(255) as u8);
                        bump_u8(&cm[h1], add, wm_u8);
                        if h2 != h1 {
                            bump_u8(&cm[h2], add, wm_u8);
                        }
                        Ok(())
                    },
                );
            });
        }
        let min_emit = if n <= 1 && cuts[n] <= (1 << 17) {
            wm
        } else {
            1
        };
        self.pool[..n]
            .par_iter_mut()
            .enumerate()
            .with_max_len(1)
            .try_for_each(|(si, col)| -> Result<()> {
                col.pos_buf.clear();
                let (mut cur, end) = (cuts[si], cuts[si + 1]);
                if cm_len == 0 && only.is_none() {
                    col.pos_buf.reserve(end - cur);
                }
                let mut map: AHashMap<u64, (u64, u32, u32)> = AHashMap::new();
                while cur < end {
                    let mut hi = (cur + (1 << 17)).min(end);
                    while hi < end && corpus.slots[hi] != SEP {
                        hi += 1;
                    }
                    col.links.clear();
                    corpus.scan_live(&corpus.slots[cur..hi], cur, |l, r, pos, wt| {
                        if only.is_some_and(|cid| l != cid && r != cid) {
                            return Ok(());
                        }
                        let key = pack_pair(l, r);
                        if cm_len > 0 {
                            let (h1, h2) = cm_buckets(key, cm_mask);
                            if cm[h1].load(Relaxed) < wm_u8 || cm[h2].load(Relaxed) < wm_u8 {
                                return Ok(());
                            }
                        }
                        let idx = col.links.len() as u32;
                        let e = map.entry(key).or_insert((0, u32::MAX, 0));
                        e.0 =
                            e.0.checked_add(wt)
                                .filter(|&s| s <= i64::MAX as u64)
                                .ok_or(BpeTrainerError::PairCountOverflow)?;
                        col.links.push((pos, e.1));
                        (e.1, e.2) = (idx, e.2 + 1);
                        Ok(())
                    })?;
                    for (k, (c, head, len)) in map.drain() {
                        if c >= min_emit {
                            col.emit_chain(k, c as i64, head, len);
                        }
                    }
                    cur = hi;
                }
                col.links = Vec::new();
                if only.is_none()
                    && total_words > 0
                    && let Some(p) = progress
                {
                    p.inc(((total_words * (si + 1)) / n - (total_words * si) / n) as u64);
                }
                Ok(())
            })?;
        self.commit_pool(n, None)?;
        for col in &mut self.pool[..n] {
            col.pos_buf.shrink_to(4096);
        }
        Ok(())
    }

    pub(super) fn apply_rules(
        &mut self,
        corpus: &mut Corpus,
        vocab_len: usize,
        rules: &[(Pair, u32, Positions)],
        collided: Option<u32>,
    ) -> Result<()> {
        let workers = rayon::current_num_threads();
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let n = corpus.cuts.len().saturating_sub(1);
        let par = workers > 1 && n > 1 && total_occ >= 2048;
        let ways = if par { (total_occ >> 9).clamp(2, n) } else { 1 };
        let min_born = if par || collided.is_some() {
            1
        } else {
            self.watermark
        };
        let min_new_id = if rules.len() == 1 {
            u32::MAX
        } else {
            rules[0].1
        };
        let meta = (&corpus.runs[..], corpus.unit_start, corpus.max_len);
        let shards = &self.shards[..];
        let step = |s: &mut [u32], b: usize, col: &mut StripeCollector| {
            col.pos_buf.clear();
            col.links.clear();
            col.map.resize(vocab_len * 2, u32::MAX);
            let (lo, hi) = (b as u32, (b + s.len()) as u32);
            for &(pair, new_id, ref pos) in rules {
                let occ = if par { slice_range(pos, lo, hi) } else { pos };
                let cfg = (pair, new_id, min_born, min_new_id);
                col.merge_stripe(s, b, meta, shards, cfg, occ);
            }
        };
        if !par {
            step(&mut corpus.slots, 0, &mut self.pool[0]);
        } else {
            let (mut slices, mut rest) = (Vec::with_capacity(ways), corpus.slots.as_mut_slice());
            for k in 0..ways {
                let (c0, c1) = (corpus.cuts[k * n / ways], corpus.cuts[(k + 1) * n / ways]);
                let (h, t) = rest.split_at_mut(c1 - c0);
                slices.push((c0, h));
                rest = t;
            }
            slices
                .into_par_iter()
                .zip(&mut self.pool[..ways])
                .with_max_len(1)
                .for_each(|((b, s), col)| step(s, b, col));
        }
        if self.commit_pool(ways, collided)?
            && let Some(cid) = collided
        {
            self.scan_corpus(corpus, Some(cid), 0, &None)?;
        }
        Ok(())
    }

    fn commit_pool(&mut self, active: usize, collided: Option<u32>) -> Result<bool> {
        let (mut mask, mut total_deltas) = (0u64, 0usize);
        for part in &mut self.pool[..active] {
            let mut m = std::mem::take(&mut part.mask);
            mask |= m;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = &mut part.by_shard[s];
                total_deltas += src.len();
                let dst = &mut self.shards[s].inbox;
                if dst.is_empty() {
                    std::mem::swap(dst, src);
                } else {
                    dst.append(src);
                }
            }
        }
        if mask == 0 {
            return Ok(false);
        }
        let wm = self.watermark;
        let par_commit = active > 1 && total_deltas >= 1024 && mask.count_ones() >= 4;
        let mut need_refresh = if par_commit {
            let pool = &self.pool[..active];
            self.shards
                .par_iter_mut()
                .with_max_len(1)
                .map(|sh| sh.commit(wm, collided, pool))
                .try_reduce(|| false, |a, b| Ok(a || b))?
        } else {
            false
        };
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if !par_commit {
                need_refresh |= self.shards[s].commit(wm, collided, &self.pool[..active])?;
            }
            let mut out = std::mem::take(&mut self.shards[s].out);
            for &(k, t) in &out {
                self.enqueue(k, t);
            }
            out.clear();
            self.shards[s].out = out;
        }
        for part in &mut self.pool[..active] {
            part.pos_buf.clear();
        }
        Ok(need_refresh)
    }
}

#[derive(Clone, Copy, Default)]
struct NeighborGroup {
    tag: u32,
    head: u32,
    len: u32,
    removed: u64,
    born: u64,
}

#[derive(Default)]
struct StripeCollector {
    stripe: u16,
    map: Vec<u32>,
    groups: Vec<NeighborGroup>,
    links: Vec<(u32, u32)>,
    pos_buf: Positions,
    mask: u64,
    by_shard: Vec<Vec<FlatDelta>>,
}

impl StripeCollector {
    fn new(stripe: u16) -> Self {
        Self {
            stripe,
            by_shard: vec![Vec::new(); BITS],
            ..Default::default()
        }
    }

    #[inline(always)]
    fn push_delta(&mut self, key: u64, diff: i64, off: u32, len: u32) {
        let s = shard_of(key);
        self.mask |= 1 << s;
        self.by_shard[s].push((key, diff, off, len, self.stripe));
    }

    #[inline(always)]
    fn emit_chain(&mut self, key: u64, diff: i64, mut head: u32, len: u32) {
        let off = self.pos_buf.len();
        if len > 0 {
            self.pos_buf.resize(off + len as usize, 0);
            let mut dst = off + len as usize;
            while head != u32::MAX {
                dst -= 1;
                let (p, next) = self.links[head as usize];
                self.pos_buf[dst] = p;
                head = next;
            }
        }
        self.push_delta(key, diff, off as u32, len);
    }

    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, weight: u64, born_pos: Option<u32>) {
        let tag = (nbr << 1) | (side as u32);
        let slot = &mut self.map[tag as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push(NeighborGroup {
                tag,
                head: u32::MAX,
                ..Default::default()
            });
        }
        let g = &mut self.groups[*slot as usize];
        g.removed += weight;
        if let Some(p) = born_pos {
            let idx = self.links.len() as u32;
            self.links.push((p, g.head));
            (g.head, g.len, g.born) = (idx, g.len + 1, g.born + weight);
        }
    }

    #[inline]
    fn merge_stripe(
        &mut self,
        tok: &mut [u32],
        base: usize,
        (runs, unit_start, max_len): (&[(u32, u64)], u32, usize),
        shards: &[Shard],
        ((a, b), id, min_born, min_new_id): (Pair, u32, u64, u32),
        occ: &[u32],
    ) {
        let (bound, mut min_pos, mut r_idx, mut run_end, mut wt) =
            ((base + tok.len()) as u32, 0usize, 0, 0u32, 1u64);
        for &gp in occ {
            let p = gp as usize - base;
            if p < min_pos || (tok[p] & !MULTI_TAG) != a {
                continue;
            }
            let sa = span_at(tok, p);
            let q = p + sa;
            let Some(&vb) = tok.get(q) else { continue };
            if (vb & !MULTI_TAG) != b {
                continue;
            }
            let sb = span_at(tok, q);
            let (sid, after) = (sa + sb, q + sb);
            if !span_ok(sid, max_len) {
                continue;
            }
            min_pos = after;
            if gp >= run_end {
                (wt, run_end) = advance_run(runs, &mut r_idx, unit_start, gp, bound);
            }
            let vl = tok[p - 1];
            if vl != SEP {
                let ls = if vl < SPAN_TAG {
                    1
                } else {
                    (vl & !SPAN_TAG) as usize
                };
                let l = if ls == 1 { vl } else { tok[p - ls] & ID_MASK };
                if span_ok(ls + sa, max_len) {
                    self.record(0, l, wt, (ls + sid < max_len).then_some(gp - ls as u32));
                }
            }
            let vr = tok.get(after).copied().unwrap_or(SEP);
            if vr != SEP {
                let (r, rs) = (vr & ID_MASK, span_at(tok, after));
                if span_ok(sb + rs, max_len) {
                    self.record(1, r, wt, (sid + rs < max_len).then_some(gp));
                }
            }
            let sid_tag = (sid as u32) | SPAN_TAG;
            (tok[p], tok[q], tok[p + 1], tok[after - 1]) =
                (id | MULTI_TAG, SPAN_TAG, sid_tag, sid_tag);
        }
        for i in 0..self.groups.len() {
            let g = self.groups[i];
            self.map[g.tag as usize] = u32::MAX;
            let (side, nbr) = (g.tag & 1, g.tag >> 1);
            let (x, y) = if side == 0 { (nbr, a) } else { (b, nbr) };
            if g.removed != 0 && (x, y) != (a, b) {
                let k = pack_pair(x, y);
                if x == id || y == id || x >= min_new_id || y >= min_new_id {
                    self.push_delta(k, -(g.removed as i64), 0, 0);
                } else if let Some((cnt, _)) = shards[shard_of(k)].pairs.get(&k) {
                    cnt.fetch_sub(g.removed, Relaxed);
                }
            }
            if g.len > 0 && g.born >= min_born {
                let (u, v) = if side == 0 { (nbr, id) } else { (id, nbr) };
                self.emit_chain(pack_pair(u, v), g.born as i64, g.head, g.len);
            }
        }
        self.groups.clear();
        self.links.clear();
    }
}

impl Shard {
    fn commit(
        &mut self,
        watermark: u64,
        collided: Option<u32>,
        pool: &[StripeCollector],
    ) -> Result<bool> {
        self.out.clear();
        let n = self.inbox.len();
        if n == 0 {
            return Ok(false);
        }
        if n > 1 {
            self.inbox.sort_unstable_by_key(|d| (d.0, d.4, d.2));
        }
        let extend_pos = |dst: &mut Positions, slice: &[FlatDelta]| {
            for &(_, _, off, len, stripe) in slice {
                if len > 0 {
                    let o = off as usize;
                    dst.extend_from_slice(&pool[stripe as usize].pos_buf[o..o + len as usize]);
                }
            }
        };
        let to_u64 = |v: i128| {
            i64::try_from(v)
                .map_err(|_| BpeTrainerError::PairCountOverflow)
                .map(|x| x as u64)
        };
        let (mut need_refresh, mut i) = (false, 0);
        while i < n {
            let (start, key) = (i, self.inbox[i].0);
            let (mut signed, mut add_len) = (0i128, 0usize);
            while i < n && self.inbox[i].0 == key {
                signed += i128::from(self.inbox[i].1);
                add_len += self.inbox[i].3 as usize;
                i += 1;
            }
            if let Some((cnt, old_pos)) = self.pairs.get_mut(&key) {
                let prev = cnt.load(Relaxed);
                let next = i128::from(prev) + signed;
                if next < i128::from(watermark) {
                    self.pairs.remove(&key);
                } else {
                    let total = to_u64(next)?;
                    cnt.store(total, Relaxed);
                    if add_len > 0 {
                        old_pos.reserve(add_len);
                        extend_pos(old_pos, &self.inbox[start..i]);
                    }
                    if total > prev {
                        self.out.push((key, total));
                    }
                }
            } else {
                let (x, y) = unpack_pair(key);
                if let Some(cid) = collided
                    && watermark > 1
                    && signed > 0
                    && (x == cid || y == cid)
                {
                    need_refresh = true;
                }
                if signed >= i128::from(watermark) && add_len > 0 {
                    let total = to_u64(signed)?;
                    let mut pos = Vec::with_capacity(add_len);
                    extend_pos(&mut pos, &self.inbox[start..i]);
                    self.pairs.insert(key, (AtomicU64::new(total), pos));
                    self.out.push((key, total));
                }
            }
        }
        self.inbox.clear();
        Ok(need_refresh)
    }
}
