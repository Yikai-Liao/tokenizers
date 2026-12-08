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
//! 4. **Combinatorial `Count-Min` upper-bound watermark**:
//!    Two-hash `AtomicU8` saturating counters over-approximate pair counts (`zero` false negatives
//!    for `count >= watermark`). If a merged token string collides with a pre-existing token ID
//!    (`collided = Some(cid)`) and crosses `watermark > 1`, `scan_corpus(..., Some(cid), ...)`
//!    backfills any previously filtered positions of `cid`.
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
type Delta = (u64, i64, Positions);

/// Lock-free-fast-path thread-indexed pool bounding scratch state to `workers + 1` instances
/// while allowing fine-grained `.with_max_len(1)` work stealing across heterogeneous P/E cores.
struct WorkerPool<T>(Vec<Mutex<T>>);

impl<T> WorkerPool<T> {
    fn new(workers: usize, mut init: impl FnMut() -> T) -> Self {
        Self((0..=workers).map(|_| Mutex::new(init())).collect())
    }

    fn into_vec(self) -> Vec<T> {
        self.0
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect()
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let len = self.0.len();
        let start = rayon::current_thread_index().map_or(len - 1, |i| i % len);
        for off in 0..len {
            if let Ok(mut guard) = self.0[(start + off) % len].try_lock() {
                return f(&mut guard);
            }
        }
        f(&mut self.0[start].lock().unwrap())
    }
}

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
    let locals = WorkerPool::new(workers, || {
        CountMap::with_capacity_and_hasher(16_384, hasher.clone())
    });
    let shards: [Mutex<CountMap>; BITS] =
        std::array::from_fn(|_| Mutex::new(CountMap::with_hasher(hasher.clone())));
    let flush = |local: &mut CountMap| {
        let mut part: [Vec<(CompactString, u64)>; BITS] = std::array::from_fn(|_| Vec::new());
        for (w, c) in local.drain() {
            part[(hasher.hash_one(w.as_str()) as usize) & (BITS - 1)].push((w, c));
        }
        for (sh, src) in shards.iter().zip(part).filter(|(_, s)| !s.is_empty()) {
            let mut dst = sh.lock().unwrap();
            for (w, c) in src {
                *dst.entry(w).or_default() += c;
            }
        }
    };
    let (mut iter, mut warm) = (iterator.fuse(), workers);
    std::iter::from_fn(|| {
        let take = if warm > 0 {
            warm -= 1;
            64
        } else {
            2048
        };
        let batch: Vec<_> = iter.by_ref().take(take).collect();
        (!batch.is_empty()).then_some(batch)
    })
    .par_bridge()
    .try_for_each(|batch| -> Result<()> {
        locals.with(|local| -> Result<()> {
            for seq in batch {
                for w in process(seq.as_ref())? {
                    if add(local, w) && local.len() >= 32_768 {
                        flush(local);
                    }
                }
            }
            Ok(())
        })
    })?;
    locals.into_vec().into_par_iter().for_each(|mut local| {
        if !local.is_empty() {
            flush(&mut local);
        }
    });
    let mut maps = shards.map(|m| m.into_inner().unwrap());
    let extra: usize = maps[1..].iter().map(|m| m.len()).sum();
    let mut out = std::mem::take(&mut maps[0]);
    out.reserve(extra);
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

struct CharTable {
    pages: Vec<u16>,
    dirty: Vec<u16>,
    slots: Vec<(u8, u64)>,
}

impl CharTable {
    fn new() -> Self {
        Self {
            pages: vec![u16::MAX; UNICODE_LEN >> PAGE_BITS],
            dirty: Vec::new(),
            slots: Vec::new(),
        }
    }

    #[inline(always)]
    fn add(&mut self, c: char, bit: u8, wt: u64) {
        let (p, off) = ((c as usize) >> PAGE_BITS, (c as usize) & (PAGE_LEN - 1));
        if self.pages[p] == u16::MAX {
            self.pages[p] = (self.slots.len() >> PAGE_BITS) as u16;
            self.dirty.push(p as u16);
            self.slots.resize(self.slots.len() + PAGE_LEN, (0, 0));
        }
        let e = &mut self.slots[((self.pages[p] as usize) << PAGE_BITS) + off];
        e.0 |= bit;
        e.1 = e.1.saturating_add(wt);
    }

    fn merge_from(&mut self, other: &Self) {
        for &p in &other.dirty {
            let src = (other.pages[p as usize] as usize) << PAGE_BITS;
            for (i, &(m, f)) in other.slots[src..src + PAGE_LEN].iter().enumerate() {
                if (m != 0 || f != 0)
                    && let Some(c) = char::from_u32(((p as u32) << PAGE_BITS) | i as u32)
                {
                    self.add(c, m, f);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WordSlot {
    entry_idx: usize,
    offset_or_len: usize,
    weight: u64,
}

struct CharLookup {
    arena: Vec<u32>,
    page_off: Vec<u32>,
    shift: usize,
}

impl CharLookup {
    #[inline(always)]
    fn get(&self, c: char, role: usize) -> u32 {
        let mask = (1 << self.shift) - 1;
        let idx = ((c as usize) << self.shift) | (role & mask);
        self.arena[self.page_off[idx >> PAGE_BITS] as usize + (idx & (PAGE_LEN - 1))]
    }
}

pub(super) struct Corpus {
    slots: Vec<u32>,
    cuts: Vec<usize>,
    runs: Vec<(u32, u64)>,
    unit_start: u32,
    max_len: usize,
}

struct AlphabetScan {
    chars: Vec<(char, u8, u64)>,
    truncated: bool,
    words: Vec<WordSlot>,
    heavy: usize,
}

fn collect_alphabet<S: AsRef<str> + Sync>(
    trainer: &BpeTrainer,
    entries: &[(S, u64)],
    has_affix: bool,
    workers: usize,
    progress: &Option<ProgressBar>,
) -> AlphabetScan {
    let chunk = entries.len().div_ceil(workers * 16).max(64);
    let char_tables = WorkerPool::new(workers, CharTable::new);
    let mut parts: Vec<(Vec<WordSlot>, Vec<WordSlot>)> = entries
        .par_chunks(chunk)
        .enumerate()
        .with_max_len(1)
        .map(|(ci, slice)| {
            let (mut hl, mut ul) = (Vec::new(), Vec::new());
            char_tables.with(|ct| {
                for (off, (word, weight)) in slice.iter().enumerate() {
                    let (s, mut len) = (word.as_ref(), 0usize);
                    for (bi, c) in s.char_indices() {
                        let role = if has_affix {
                            char_role(bi, c, s.len())
                        } else {
                            0
                        };
                        ct.add(c, 1u8 << role, *weight);
                        len += 1;
                    }
                    if len >= 2 && *weight > 0 {
                        let item = WordSlot {
                            entry_idx: ci * chunk + off,
                            offset_or_len: len,
                            weight: *weight,
                        };
                        if *weight > 1 {
                            hl.push(item);
                        } else {
                            ul.push(item);
                        }
                    }
                }
            });
            if let Some(p) = progress {
                p.inc(slice.len() as u64);
            }
            (hl, ul)
        })
        .collect();

    let mut base_ct = CharTable::new();
    for &c in &trainer.initial_alphabet {
        base_ct.add(c, INIT_ALPHA_BIT, 0);
    }
    for ct in char_tables.into_vec() {
        base_ct.merge_from(&ct);
    }

    let mut words = Vec::with_capacity(parts.iter().map(|p| p.0.len() + p.1.len()).sum());
    for (hl, _) in &mut parts {
        words.append(hl);
    }
    let heavy = words.len();
    for (_, mut ul) in parts {
        words.append(&mut ul);
    }

    base_ct.dirty.sort_unstable();
    let mut chars = Vec::with_capacity(base_ct.dirty.len() * 16);
    for p in base_ct.dirty {
        let base = (base_ct.pages[p as usize] as usize) << PAGE_BITS;
        for (off, &(m, f)) in base_ct.slots[base..base + PAGE_LEN].iter().enumerate() {
            if (m != 0 || f != 0)
                && let Some(c) = char::from_u32(((p as u32) << PAGE_BITS) | off as u32)
            {
                chars.push((c, m, f));
            }
        }
    }
    let truncated = trainer.limit_alphabet.is_some_and(|lim| {
        let cut = chars.len() > lim;
        if cut {
            if lim > 0 {
                chars.select_nth_unstable_by_key(lim - 1, |&(c, m, f)| {
                    let in_init = (m & INIT_ALPHA_BIT) != 0;
                    (!in_init, Reverse(if in_init { 0 } else { f }), c as u32)
                });
            }
            chars.truncate(lim);
            chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
        }
        cut
    });
    AlphabetScan {
        chars,
        truncated,
        words,
        heavy,
    }
}

fn intern_initial_vocab(
    trainer: &BpeTrainer,
    chars: &[(char, u8, u64)],
) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, CharLookup)> {
    let pre = trainer.continuing_subword_prefix.as_deref().unwrap_or("");
    let suf = trainer.end_of_word_suffix.as_deref().unwrap_or("");
    let has_affix = !pre.is_empty() || !suf.is_empty();
    let shift = if has_affix { 2 } else { 0 };
    let decorated = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
    let affixes = [("", ""), (pre, ""), ("", suf), (pre, suf)];

    let (mut w2id, mut id2w) = (
        AHashMap::with_capacity(trainer.vocab_size),
        Vec::with_capacity(trainer.vocab_size),
    );
    for t in &trainer.special_tokens {
        intern_token(&t.content, &mut w2id, &mut id2w)?;
    }
    let (mut arena, mut page_off) = (
        vec![SEP; PAGE_LEN],
        vec![0u32; (UNICODE_LEN << shift) >> PAGE_BITS],
    );
    let mut bind = |c: char, role: usize, id: u32| {
        let idx = ((c as usize) << shift) | role;
        let p = idx >> PAGE_BITS;
        if page_off[p] == 0 {
            page_off[p] = arena.len() as u32;
            arena.resize(arena.len() + PAGE_LEN, SEP);
        }
        arena[page_off[p] as usize + (idx & (PAGE_LEN - 1))] = id;
    };
    let (mut utf8, mut buf) = ([0u8; 4], String::new());
    for &(c, _, _) in chars {
        let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
        for (role, &is_dec) in decorated.iter().enumerate().take(1 << shift) {
            if !is_dec {
                bind(c, role, id);
            }
        }
    }
    for (role, _) in decorated.iter().enumerate().skip(1).filter(|&(_, &d)| d) {
        for &(c, mask, _) in chars {
            if (mask & (1 << role)) != 0 {
                buf.clear();
                buf.extend([affixes[role].0, c.encode_utf8(&mut utf8), affixes[role].1]);
                bind(c, role, intern_token(&buf, &mut w2id, &mut id2w)?.0);
            }
        }
    }
    Ok((
        w2id,
        id2w,
        CharLookup {
            arena,
            page_off,
            shift,
        },
    ))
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
            if prev != SEP && (prev_s + s <= 2 || prev_s + s < self.max_len) {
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

    pub(super) fn build<S: AsRef<str> + Sync>(
        trainer: &BpeTrainer,
        entries: &[(S, u64)],
        progress: &Option<ProgressBar>,
    ) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, Self)> {
        let has_affix = trainer
            .continuing_subword_prefix
            .as_deref()
            .is_some_and(|p| !p.is_empty())
            || trainer
                .end_of_word_suffix
                .as_deref()
                .is_some_and(|s| !s.is_empty());
        let workers = rayon::current_num_threads().max(1);
        trainer.update_progress(progress, entries.len(), "Tokenize words");

        let AlphabetScan {
            chars,
            truncated,
            mut words,
            mut heavy,
        } = collect_alphabet(trainer, entries, has_affix, workers, progress);
        let (w2id, id2w, lookup) = intern_initial_vocab(trainer, &chars)?;

        if truncated {
            words = words
                .into_par_iter()
                .with_min_len(256)
                .filter_map(|mut w| {
                    let s = entries[w.entry_idx].0.as_ref();
                    let n = s
                        .char_indices()
                        .filter(|&(bi, c)| lookup.get(c, char_role(bi, c, s.len())) != SEP)
                        .count();
                    (n >= 2).then(|| {
                        w.offset_or_len = n;
                        w
                    })
                })
                .collect();
            heavy = words.iter().take_while(|w| w.weight > 1).count();
        }
        words[..heavy].par_sort_unstable_by_key(|w| Reverse(w.weight));

        let (mut runs, mut pos) = (Vec::<(u32, u64)>::new(), 1usize);
        for (i, w) in words.iter_mut().enumerate() {
            let next = pos
                .checked_add(w.offset_or_len + 1)
                .filter(|&n| n < SPAN_TAG as usize)
                .ok_or(BpeTrainerError::CorpusTooLarge)?;
            if i < heavy && runs.last().map(|r| r.1) != Some(w.weight) {
                runs.push((pos as u32, w.weight));
            }
            (w.offset_or_len, pos) = (pos, next);
        }
        let unit_start = words.get(heavy).map_or(pos, |w| w.offset_or_len) as u32;
        if runs.is_empty() {
            runs.push((0, 0));
        }

        let mut slots = vec![0u32; pos];
        slots[0] = SEP;
        if !words.is_empty() {
            let group = words.len().div_ceil(workers * 16).max(64);
            let (mut slices, mut rest) = (Vec::new(), &mut slots[1..]);
            for (ci, wc) in words.chunks(group).enumerate() {
                let len = words
                    .get((ci + 1) * group)
                    .map_or(rest.len(), |x| x.offset_or_len - wc[0].offset_or_len);
                let (h, t) = rest.split_at_mut(len);
                slices.push((wc, h));
                rest = t;
            }
            slices
                .into_par_iter()
                .with_max_len(1)
                .for_each(|(wc, out)| {
                    let mut j = 0;
                    for w in wc {
                        let s = entries[w.entry_idx].0.as_ref();
                        for (bi, c) in s.char_indices() {
                            let id = lookup.get(c, char_role(bi, c, s.len()));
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
        trainer.finalize_progress(progress, entries.len(), "Tokenize words");

        let target = if workers > 1 {
            (workers * 3).min(32)
        } else {
            1
        };
        let mut cuts = vec![0];
        for k in 1..target {
            let mut x = (pos * k / target).max(cuts[cuts.len() - 1] + 1);
            while x < pos && slots[x] != SEP {
                x += 1;
            }
            if x < pos {
                cuts.push(x);
            }
        }
        if cuts[cuts.len() - 1] < pos {
            cuts.push(pos);
        }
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

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (AtomicU64, Positions)>,
    inbox: Vec<Delta>,
    out: Vec<(u64, u64)>,
}

/// Sharded inverted pair index coupled with an octave-partitioned 64-bit monotone radix queue.
pub(super) struct PairIndex {
    shards: Vec<Shard>,
    octaves: [Vec<u64>; BITS],
    radix: [Vec<u64>; BITS],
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
        let max_pairs = (init_vocab as usize)
            .saturating_mul(init_vocab as usize)
            .min(corpus.slots.len());
        let auto_wm = if max_pairs <= budget.saturating_mul(16) {
            floor
        } else {
            ((max_pairs / budget.max(1).saturating_mul(8)) as u64).clamp(floor, BITS as u64)
        };
        let wm = init_wm.unwrap_or(auto_wm).max(floor);
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let mut idx = Self {
            shards: (0..BITS).map(|_| Shard::default()).collect(),
            octaves: std::array::from_fn(|_| Vec::new()),
            radix: std::array::from_fn(|_| Vec::new()),
            ready: Vec::new(),
            scratch: Vec::new(),
            cursor: 0,
            pool: (0..stripes).map(|_| StripeCollector::new()).collect(),
            init_vocab,
            floor,
            watermark: wm,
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
        let oct = oct_of(total);
        if self.cursor > 0 && oct > oct_of(self.cursor) {
            let ao = oct_of(self.cursor);
            self.octaves[ao].append(&mut self.ready);
            for slot in &mut self.radix[..=ao] {
                self.octaves[ao].append(slot);
            }
            self.cursor = 0;
        }
        if self.cursor == 0 || oct < oct_of(self.cursor) {
            return self.octaves[oct].push(key);
        }
        if total > self.cursor {
            let b = radix_bucket(self.cursor, total);
            let (low, high) = self.radix.split_at_mut(b);
            high[0].append(&mut self.ready);
            for slot in low {
                high[0].append(slot);
            }
            self.cursor = total;
        }
        self.radix[radix_bucket(self.cursor, total)].push(key);
    }

    #[inline]
    fn pair_count(&self, key: u64) -> u64 {
        self.shards[shard_of(key)]
            .pairs
            .get(&key)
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
                (
                    std::mem::take(&mut self.radix[b]),
                    ao,
                    self.cursor & !((1u64 << b) - 1),
                )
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
            pos.dedup();
        }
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
        let cuts = &corpus.cuts;
        let wm_u8 = self.watermark.min(255) as u8;
        let n = cuts.len() - 1;
        let max_pairs = (self.init_vocab as usize)
            .saturating_mul(self.init_vocab as usize)
            .min(corpus.slots.len());
        let use_cm = only.is_none() && wm_u8 >= 2 && max_pairs > 65_536;
        let cm_len = if use_cm {
            (max_pairs * 2).next_power_of_two().min(1 << 23)
        } else {
            0
        };
        let cm_mask = cm_len.saturating_sub(1);
        let cm: Vec<AtomicU8> = (0..cm_len).map(|_| AtomicU8::new(0)).collect();
        if use_cm {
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
        let accumulate = |si: usize, map: &mut AHashMap<u64, (u64, Positions)>| -> Result<()> {
            corpus.scan_live(
                &corpus.slots[cuts[si]..cuts[si + 1]],
                cuts[si],
                |l, r, pos, wt| {
                    if only.is_some_and(|cid| l != cid && r != cid) {
                        return Ok(());
                    }
                    let key = pack_pair(l, r);
                    if use_cm {
                        let (h1, h2) = cm_buckets(key, cm_mask);
                        if cm[h1].load(Relaxed) < wm_u8 || cm[h2].load(Relaxed) < wm_u8 {
                            return Ok(());
                        }
                    }
                    let e = map.entry(key).or_default();
                    e.0 =
                        e.0.checked_add(wt)
                            .filter(|&sum| sum <= i64::MAX as u64)
                            .ok_or(BpeTrainerError::PairCountOverflow)?;
                    e.1.push(pos);
                    Ok(())
                },
            )
        };
        let min_emit = if n <= 1 { self.watermark } else { 1 };
        self.pool[..n]
            .par_iter_mut()
            .enumerate()
            .with_max_len(1)
            .try_for_each(|(si, col)| -> Result<()> {
                let mut map = AHashMap::new();
                accumulate(si, &mut map)?;
                for (key, (count, pb)) in map {
                    if count >= min_emit {
                        col.emit(key, count as i64, pb);
                    }
                }
                if only.is_none()
                    && total_words > 0
                    && let Some(p) = progress
                {
                    let step = (total_words * (si + 1)) / n - (total_words * si) / n;
                    if step > 0 {
                        p.inc(step as u64);
                    }
                }
                Ok(())
            })?;
        self.commit_pool(n, None)?;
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
        let ways = if workers <= 1 || n <= 1 || total_occ < workers * 512 {
            1
        } else {
            (total_occ / 1024).clamp(2, n)
        };
        let parallel = ways >= 2;
        let min_born = if parallel || collided.is_some() {
            1
        } else {
            self.watermark
        };
        let min_new_id = if rules.len() == 1 {
            u32::MAX
        } else {
            rules[0].1
        };
        let meta = CorpusMeta {
            runs: &corpus.runs,
            unit_start: corpus.unit_start,
            max_len: corpus.max_len,
        };
        let shards = &self.shards[..];
        let step = |s: &mut [u32], b: usize, col: &mut StripeCollector| {
            col.map.resize(vocab_len * 2, u32::MAX);
            let (lo, hi) = (b as u32, (b + s.len()) as u32);
            for &(pair, new_id, ref pos) in rules {
                let occ = if parallel {
                    slice_range(pos, lo, hi)
                } else {
                    pos
                };
                let rule = MergeRule {
                    min_born,
                    min_new_id,
                    pair,
                    new_id,
                };
                merge_stripe(s, b, meta, shards, rule, occ, col);
            }
        };
        let active = if !parallel {
            step(&mut corpus.slots, 0, &mut self.pool[0]);
            1
        } else {
            let mut slices = Vec::with_capacity(ways);
            let mut rest = corpus.slots.as_mut_slice();
            let mut prev = 0usize;
            for g in 0..ways {
                let end = corpus.cuts[(g + 1) * n / ways];
                let (h, t) = rest.split_at_mut(end - prev);
                if !h.is_empty() {
                    slices.push((prev, h));
                }
                rest = t;
                prev = end;
            }
            let active = slices.len();
            slices
                .into_par_iter()
                .zip(&mut self.pool[..active])
                .with_max_len(1)
                .for_each(|((b, s), col)| step(s, b, col));
            active
        };
        if self.commit_pool(active, collided)?
            && let Some(cid) = collided
        {
            self.scan_corpus(corpus, Some(cid), 0, &None)?;
        }
        Ok(())
    }

    fn commit_pool(&mut self, active: usize, collided: Option<u32>) -> Result<bool> {
        let mut mask = 0u64;
        for part in &mut self.pool[..active] {
            let mut m = std::mem::take(&mut part.mask);
            mask |= m;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let dst = &mut self.shards[s].inbox;
                let src = &mut part.by_shard[s];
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
        let mut need_refresh = if active > 1 {
            self.shards
                .par_iter_mut()
                .with_max_len(1)
                .map(|sh| sh.commit(wm, collided))
                .try_reduce(|| false, |a, b| Ok(a || b))?
        } else {
            false
        };
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if active <= 1 {
                need_refresh |= self.shards[s].commit(wm, collided)?;
            }
            let mut out = std::mem::take(&mut self.shards[s].out);
            for &(k, t) in &out {
                self.enqueue(k, t);
            }
            out.clear();
            self.shards[s].out = out;
        }
        Ok(need_refresh)
    }
}

struct NeighborGroup {
    tag: u32,
    first_pos: u32,
    removed_weight: u64,
    born_weight: u64,
    positions: Positions,
}

#[derive(Default)]
struct StripeCollector {
    map: Vec<u32>,
    groups: Vec<NeighborGroup>,
    mask: u64,
    by_shard: Vec<Vec<Delta>>,
}

impl StripeCollector {
    fn new() -> Self {
        Self {
            by_shard: (0..BITS).map(|_| Vec::new()).collect(),
            ..Default::default()
        }
    }

    #[inline(always)]
    fn emit(&mut self, k: u64, d: i64, p: Positions) {
        let s = shard_of(k);
        self.mask |= 1 << s;
        self.by_shard[s].push((k, d, p));
    }

    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, weight: u64, born_pos: Option<u32>) {
        let tag = (nbr << 1) | (side as u32);
        let slot = &mut self.map[tag as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push(NeighborGroup {
                tag,
                first_pos: u32::MAX,
                removed_weight: 0,
                born_weight: 0,
                positions: Vec::new(),
            });
        }
        let g = &mut self.groups[*slot as usize];
        g.removed_weight += weight;
        if let Some(p) = born_pos {
            g.born_weight += weight;
            if g.first_pos == u32::MAX {
                g.first_pos = p;
            } else if g.positions.is_empty() {
                g.positions.extend_from_slice(&[g.first_pos, p]);
            } else {
                g.positions.push(p);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CorpusMeta<'a> {
    runs: &'a [(u32, u64)],
    unit_start: u32,
    max_len: usize,
}

#[derive(Clone, Copy)]
struct MergeRule {
    min_born: u64,
    min_new_id: u32,
    pair: Pair,
    new_id: u32,
}

#[inline]
fn merge_stripe(
    tok: &mut [u32],
    base: usize,
    meta: CorpusMeta<'_>,
    shards: &[Shard],
    rule: MergeRule,
    occ: &[u32],
    col: &mut StripeCollector,
) {
    let (a, b) = rule.pair;
    let id = rule.new_id;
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
        if sid > 2 && sid >= meta.max_len {
            continue;
        }
        min_pos = after;
        if gp >= run_end {
            (wt, run_end) = advance_run(meta.runs, &mut r_idx, meta.unit_start, gp, bound);
        }
        let vl = tok[p - 1];
        if vl != SEP {
            let ls = if (vl & SPAN_TAG) == 0 {
                1
            } else {
                (vl & !SPAN_TAG) as usize
            };
            let l = if ls == 1 { vl } else { tok[p - ls] & ID_MASK };
            if ls + sa <= 2 || ls + sa < meta.max_len {
                col.record(
                    0,
                    l,
                    wt,
                    (ls + sid < meta.max_len).then_some(gp - ls as u32),
                );
            }
        }
        let vr = tok.get(after).copied().unwrap_or(SEP);
        if vr != SEP {
            let (r, rs) = (vr & ID_MASK, span_at(tok, after));
            if sb + rs <= 2 || sb + rs < meta.max_len {
                col.record(1, r, wt, (sid + rs < meta.max_len).then_some(gp));
            }
        }
        let sid_tag = (sid as u32) | SPAN_TAG;
        (tok[p], tok[q], tok[p + 1], tok[after - 1]) = (id | MULTI_TAG, SPAN_TAG, sid_tag, sid_tag);
    }
    let mut taken = std::mem::take(&mut col.groups);
    for g in taken.drain(..) {
        col.map[g.tag as usize] = u32::MAX;
        let (side, nbr) = (g.tag & 1, g.tag >> 1);
        let (x, y) = if side == 0 { (nbr, a) } else { (b, nbr) };
        if g.removed_weight != 0 && (x, y) != (a, b) {
            let k = pack_pair(x, y);
            if x == id || y == id || x >= rule.min_new_id || y >= rule.min_new_id {
                col.emit(k, -(g.removed_weight as i64), Vec::new());
            } else if let Some((cnt, _)) = shards[shard_of(k)].pairs.get(&k) {
                cnt.fetch_sub(g.removed_weight, Relaxed);
            }
        }
        if g.first_pos != u32::MAX && g.born_weight >= rule.min_born {
            let (u, v) = if side == 0 { (nbr, id) } else { (id, nbr) };
            col.emit(
                pack_pair(u, v),
                g.born_weight as i64,
                if g.positions.is_empty() {
                    vec![g.first_pos]
                } else {
                    g.positions
                },
            );
        }
    }
    col.groups = taken;
}

impl Shard {
    fn commit(&mut self, watermark: u64, collided: Option<u32>) -> Result<bool> {
        self.out.clear();
        let n = self.inbox.len();
        if n == 0 {
            return Ok(false);
        }
        if n > 1 {
            self.inbox.sort_by_key(|d| d.0);
        }
        let (mut need_refresh, mut i) = (false, 0);
        while i < n {
            let (start, key) = (i, self.inbox[i].0);
            let (mut signed, mut add_len) = (0i128, 0usize);
            while i < n && self.inbox[i].0 == key {
                signed += i128::from(self.inbox[i].1);
                add_len += self.inbox[i].2.len();
                i += 1;
            }
            if let Some((cnt, old_pos)) = self.pairs.get_mut(&key) {
                let prev = cnt.load(Relaxed);
                let next = i128::from(prev) + signed;
                if next < i128::from(watermark) {
                    self.pairs.remove(&key);
                } else {
                    let total =
                        i64::try_from(next).map_err(|_| BpeTrainerError::PairCountOverflow)? as u64;
                    cnt.store(total, Relaxed);
                    if add_len > 0 {
                        old_pos.reserve(add_len);
                        for d in &mut self.inbox[start..i] {
                            old_pos.append(&mut d.2);
                        }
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
                    let total = i64::try_from(signed)
                        .map_err(|_| BpeTrainerError::PairCountOverflow)?
                        as u64;
                    let pos = if start + 1 == i {
                        std::mem::take(&mut self.inbox[start].2)
                    } else {
                        let mut p = Vec::with_capacity(add_len);
                        for d in &mut self.inbox[start..i] {
                            p.append(&mut d.2);
                        }
                        p
                    };
                    self.pairs.insert(key, (AtomicU64::new(total), pos));
                    self.out.push((key, total));
                }
            }
        }
        self.inbox.clear();
        Ok(need_refresh)
    }
}
