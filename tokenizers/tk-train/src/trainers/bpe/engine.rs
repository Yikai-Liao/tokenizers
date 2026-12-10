//! Deterministic parallel Strict BPE training engine.
//!
//! # Architecture & Core Invariants
//!
//! 1. **Boundary-Tagged Flat Token Plane (`Corpus<T>`)**:
//!    Active words live in a single contiguous slice `[SEP, tok_0, ..., tok_k, SEP, ...]`.
//!    Merging adjacent tokens of physical widths `sa` and `sb` at `p` writes the new token ID
//!    at `slots[p]` and stamps `SPAN | (sa + sb)` at both interior boundaries `slots[p + 1]`
//!    and `slots[p + sa + sb - 1]`. Readers step forward (`span_at`) or backward (`slots[p - 1]`)
//!    across arbitrarily wide merged spans in `O(1)` without linked-list pointers.
//!
//! 2. **Dynamic `u16 -> u32` Plane Promotion & In-Place Physical Compaction**:
//!    Training starts on a `2 B/slot` `Corpus<u16>` whenever the initial alphabet fits below
//!    `SEP16` (`32,767`), regardless of target `vocab_size` (`128k-256k`) or line length.
//!    At watermark transitions, when `max_token_length` is unconstrained and dead `SPAN` slots
//!    exceed a third of the plane, a two-stage parallel in-place compactor collapses every
//!    multi-slot token back to width `1`, drops completed single-token words (which contain
//!    zero pairs forever), and releases physical RSS before indexing lower-frequency pairs.
//!    When `vocab_size > 32,767` and token IDs reach `SEP16`, the already-collapsed `u16`
//!    plane promotes seamlessly to `Corpus<u32>`.
//!
//! 3. **Certified Greedy Batching & Exact 3-Gram Disjointness Lookahead**:
//!    Let accepted batch rules `M_0 .. M_{k-1}` be pairwise non-overlapping in `Corpus`.
//!    By the *Adjacent-Bridge Dominance Lemma*, every newly born pair `B` (`(X, id_j)`,
//!    `(id_i, Y)`, or `(id_i, id_j)`) created by `M_0 .. M_{k-1}` requires a pre-batch bridge
//!    pair `Q` (`(X, l_j)`, `(r_i, Y)`, or `(r_i, l_j)`) that physically overlaps some `M_j`
//!    at every occurrence of `B`, with `count_before(Q) >= count_after(B)` and strict
//!    tie-break priority over any candidate `P` that `B` could beat. Because we never skip an
//!    unaccepted heap head, testing symbol disjointness in `O(1)`—and falling back in the long
//!    tail to an exact linear two-pointer check (`shares_middle_token`) verifying zero live
//!    3-gram overlap—widens long-tail batches while guaranteeing 100% bit-identical sequential
//!    greedy BPE `(Vocab, Merges)` output.
//!
//! 4. **Occurrence-Quantile `SEP` Partitioning & Lock-Free Indexed Stripes**:
//!    Because heavy words are sorted to the front of `Corpus` for RLE weight compression,
//!    uniform spatial slicing would concentrate merges into stripe 0. `PairIndex::apply`
//!    samples the batch's actual occurrence quantiles, snaps cut points to `SEP` boundaries,
//!    and zips slices directly with persistent `Stripe`s without locks.
//!
//! 5. **Conservative-Update `AtomicU8` Count-Min & Self-Compacting `PosArena`**:
//!    Full scans prefilter low-frequency pairs through one shared `L2`-resident Count-Min
//!    sketch updated via lock-free Conservative Update (`AtomicU8::fetch_max`), then store
//!    surviving inverted lists inline (`<= 2` positions) or as ZigZag delta-LEB128 byte spans
//!    inside per-shard `PosArena`s that compact dead space in place before reallocating.

#![forbid(unsafe_code)]

use super::{BpeTrainer, BpeTrainerError, TrainOut};
use crate::progress::{ProgressBar, ProgressFormat, ProgressStyle};
use ahash::{AHashMap, AHashSet, RandomState};
use compact_str::CompactString;
use rayon::{iter::*, slice::ParallelSliceMut};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use tk_encode::{Result, models::bpe::Pair};

const SEP32: u32 = 0x7FFF_FFFF;
const SPAN32: u32 = 0x8000_0000;
const SEP16: u16 = 0x7FFF;
const SPAN16: u32 = 0x8000;
const SHARDS: usize = 64;
const LOC_INDEX_MASK: u32 = 0x03FF_FFFF;
const BUCKET_TAG_MASK: u32 = 0xFC00_0000;
const ROLE_INITIAL: u8 = 0x80;
const PAR_OCC_FLOOR: usize = 8_192;
const MAX_LOOKAHEAD_RULES: usize = 32;
const HOT_LEN: usize = 8_192;
const HOT_MASK: u64 = (HOT_LEN - 1) as u64;
const FEED_FLUSH_CAP: usize = 2_048;

type WordEntry = (CompactString, u64);
type VocabMap = AHashMap<CompactString, u32>;
type HeapItem = (u64, Reverse<u64>);

fn feed_hasher() -> RandomState {
    RandomState::with_seeds(
        0x9e37_79b9_7f4a_7c15,
        0x517c_c1b7_2722_0a95,
        0x2545_f491_4f6c_dd1d,
        0xbf58_476d_1ce4_e5b9,
    )
}

#[inline(always)]
fn shard_from_word_hash(hash: u64) -> usize {
    ((hash >> 24) as usize) & (SHARDS - 1)
}

#[inline(always)]
fn fold_word_hash(hash: u64) -> u32 {
    (hash ^ (hash >> 33)) as u32
}

fn trim_vec<T>(v: &mut Vec<T>, limit: usize) {
    v.clear();
    if v.capacity() > limit {
        *v = Vec::new();
    }
}

/// Single authority for `(shard_idx, entry_idx)` packed into 32 bits (`6-bit` shard, `26-bit` index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WordLoc(u32);

impl WordLoc {
    fn new(shard: usize, index: u32) -> Self {
        Self(((shard as u32) << 26) | index)
    }

    fn shard(self) -> usize {
        (self.0 >> 26) as usize
    }

    fn index(self) -> usize {
        (self.0 & LOC_INDEX_MASK) as usize
    }
}

/// Uniform read-only view over sharded `Words` (from `feed`) or borrowed map slices (`do_train`).
pub(super) trait WordStore: Sync {
    fn shard_count(&self) -> usize;
    fn shard_len(&self, shard: usize) -> usize;
    fn entry(&self, loc: WordLoc) -> (&str, u64);
}

#[derive(Debug, Clone, Default, Eq)]
pub(super) struct Words(pub(super) Vec<Box<[WordEntry]>>);

impl WordStore for Words {
    fn shard_count(&self) -> usize {
        self.0.len()
    }

    fn shard_len(&self, shard: usize) -> usize {
        self.0[shard].len()
    }

    fn entry(&self, loc: WordLoc) -> (&str, u64) {
        let (w, c) = &self.0[loc.shard()][loc.index()];
        (w.as_str(), *c)
    }
}

struct BorrowedMapStore<'a> {
    chunks: Vec<&'a [(&'a str, u64)]>,
}

impl WordStore for BorrowedMapStore<'_> {
    fn shard_count(&self) -> usize {
        self.chunks.len()
    }

    fn shard_len(&self, shard: usize) -> usize {
        self.chunks[shard].len()
    }

    fn entry(&self, loc: WordLoc) -> (&str, u64) {
        self.chunks[loc.shard()][loc.index()]
    }
}

impl PartialEq for Words {
    fn eq(&self, other: &Self) -> bool {
        let map: AHashMap<&str, u64> = other
            .0
            .iter()
            .flatten()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        let total: usize = self.0.iter().map(|s| s.len()).sum();
        total == map.len()
            && self
                .0
                .iter()
                .flatten()
                .all(|(k, v)| map.get(k.as_str()) == Some(v))
    }
}

impl Serialize for Words {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().flatten().map(|(k, v)| (k, v)))
    }
}

impl<'de> Deserialize<'de> for Words {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let map = AHashMap::<CompactString, u64>::deserialize(d)?;
        let entries: Vec<WordEntry> = map.into_iter().collect();
        let boxed = (!entries.is_empty()).then(|| entries.into_boxed_slice());
        Ok(Self(boxed.into_iter().collect()))
    }
}

enum CacheSpill {
    Hit,
    Evicted(u64, CompactString, u64),
    Bypass(u64, String),
}

/// Fixed-capacity (`HOT_LEN = 8192`) SoA L1-resident heavy-hitter token accumulator.
///
/// Indexing by `(hash as usize) & (HOT_LEN - 1)` into fixed `[T; HOT_LEN]` arrays eliminates
/// bounds checks statically, and `(meta & !HOT_MASK) | (slot as u64)` reconstructs all 64 bits
/// of the evicted word's hash without storing a separate hash array.
struct HotCache {
    meta: Box<[u64; HOT_LEN]>,
    words: Box<[CompactString; HOT_LEN]>,
}

impl HotCache {
    fn new() -> Self {
        Self {
            meta: vec![0u64; HOT_LEN].into_boxed_slice().try_into().unwrap(),
            words: vec![CompactString::const_new(""); HOT_LEN]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }

    #[inline(always)]
    fn push(&mut self, word: String, hash: u64) -> CacheSpill {
        let slot = (hash as usize) & (HOT_LEN - 1);
        let meta = self.meta[slot];
        let cnt = meta & HOT_MASK;
        if cnt != 0 && ((meta ^ hash) & !HOT_MASK) == 0 && self.words[slot] == word {
            if cnt < HOT_MASK {
                self.meta[slot] = meta + 1;
                return CacheSpill::Hit;
            }
            self.meta[slot] = (hash & !HOT_MASK) | 1;
            return CacheSpill::Evicted(hash, self.words[slot].clone(), HOT_MASK);
        }
        if cnt == 0 {
            self.meta[slot] = (hash & !HOT_MASK) | 1;
            self.words[slot] = CompactString::from(word);
            CacheSpill::Hit
        } else if cnt == 1 || ((hash >> 16) & 31) == 0 {
            let evicted_hash = (meta & !HOT_MASK) | (slot as u64);
            self.meta[slot] = (hash & !HOT_MASK) | 1;
            let prev = std::mem::replace(&mut self.words[slot], CompactString::from(word));
            CacheSpill::Evicted(evicted_hash, prev, cnt)
        } else {
            CacheSpill::Bypass(hash, word)
        }
    }

    fn drain(self, mut f: impl FnMut(u64, CompactString, u64)) {
        for (slot, (&meta, cs)) in self.meta.iter().zip(*self.words).enumerate() {
            let cnt = meta & HOT_MASK;
            if cnt != 0 {
                f((meta & !HOT_MASK) | (slot as u64), cs, cnt);
            }
        }
    }
}

/// Per-shard open-addressed frequency table with 6-bit hash tags, transient `u32` folded hashes
/// for string-free table growth, and 50% max load factor.
#[derive(Default)]
struct WordTable {
    entries: Vec<WordEntry>,
    hashes: Vec<u32>,
    buckets: Vec<u32>,
}

impl WordTable {
    #[inline]
    fn add<S: AsRef<str> + Into<CompactString>>(&mut self, hash: u64, word: S, count: u64) {
        if self.entries.len() * 2 >= self.buckets.len() {
            let cap = (self.buckets.len() * 2).max(256);
            self.buckets.clear();
            self.buckets.resize(cap, u32::MAX);
            let mask = cap - 1;
            for (idx, &fh) in self.hashes.iter().enumerate() {
                if idx >= LOC_INDEX_MASK as usize {
                    break;
                }
                let mut slot = (fh as usize) & mask;
                while self.buckets[slot] != u32::MAX {
                    slot = (slot + 1) & mask;
                }
                self.buckets[slot] = (fh & BUCKET_TAG_MASK) | (idx as u32);
            }
        }
        let fh = fold_word_hash(hash);
        let (mask, s, tag) = (self.buckets.len() - 1, word.as_ref(), fh & BUCKET_TAG_MASK);
        let mut slot = (fh as usize) & mask;
        while self.buckets[slot] != u32::MAX {
            let packed = self.buckets[slot];
            let idx = (packed & LOC_INDEX_MASK) as usize;
            if (packed & BUCKET_TAG_MASK) == tag && self.entries[idx].0 == s {
                self.entries[idx].1 = self.entries[idx].1.saturating_add(count);
                return;
            }
            slot = (slot + 1) & mask;
        }
        let idx = self.entries.len() as u32;
        if idx < LOC_INDEX_MASK {
            self.buckets[slot] = tag | idx;
            self.hashes.push(fh);
        }
        self.entries.push((word.into(), count));
    }
}

fn finish_tables(mut tables: [WordTable; SHARDS]) -> Words {
    for t in &mut tables {
        t.buckets = Vec::new();
        t.hashes = Vec::new();
    }
    let mut out = Vec::with_capacity(SHARDS);
    for t in tables {
        if !t.entries.is_empty() {
            out.push(t.entries.into_boxed_slice());
        }
    }
    Words(out)
}

pub(super) fn count_feed<I, S, F>(it: I, proc_fn: &F) -> Result<Words>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
    F: Fn(&str) -> Result<Vec<String>> + Sync,
{
    let rs = feed_hasher();
    if rayon::current_num_threads() <= 1 {
        let mut shards: [WordTable; SHARDS] = std::array::from_fn(|_| WordTable::default());
        let mut hot: Option<HotCache> = None;
        for seq in it {
            let toks = proc_fn(seq.as_ref())?;
            if toks.is_empty() {
                continue;
            }
            let cache = hot.get_or_insert_with(HotCache::new);
            for w in toks {
                let h = rs.hash_one(w.as_str());
                match cache.push(w, h) {
                    CacheSpill::Hit => {}
                    CacheSpill::Evicted(eh, cs, cnt) => {
                        shards[shard_from_word_hash(eh)].add(eh, cs, cnt);
                    }
                    CacheSpill::Bypass(eh, raw) => {
                        shards[shard_from_word_hash(eh)].add(eh, raw, 1);
                    }
                }
            }
        }
        if let Some(cache) = hot {
            cache.drain(|eh, cs, cnt| shards[shard_from_word_hash(eh)].add(eh, cs, cnt));
        }
        return Ok(finish_tables(shards));
    }

    type SpillItem = (u64, CompactString, u64);
    let shards: [Mutex<WordTable>; SHARDS] = std::array::from_fn(|_| Mutex::default());
    let flush = |out: &mut Vec<SpillItem>, next: &mut [u16; FEED_FLUSH_CAP]| {
        let mut head = [u16::MAX; SHARDS];
        for (idx, &(eh, _, _)) in out.iter().enumerate() {
            let s = shard_from_word_hash(eh);
            next[idx] = head[s];
            head[s] = idx as u16;
        }
        for try_only in [true, false] {
            for (s, h0) in head.iter_mut().enumerate() {
                if *h0 == u16::MAX {
                    continue;
                }
                let Some(mut table) = (if try_only {
                    shards[s].try_lock().ok()
                } else {
                    Some(shards[s].lock().unwrap())
                }) else {
                    continue;
                };
                let mut cur = std::mem::replace(h0, u16::MAX);
                while cur != u16::MAX {
                    let (eh, cs, cnt) = &mut out[cur as usize];
                    let item = std::mem::replace(cs, CompactString::const_new(""));
                    table.add(*eh, item, *cnt);
                    cur = next[cur as usize];
                }
            }
        }
        out.clear();
    };

    let (iter, err) = (Mutex::new(it.fuse()), Mutex::new(None));
    let stop = AtomicBool::new(false);
    rayon::broadcast(|_| {
        let mut batch = Vec::with_capacity(512);
        let mut hot: Option<HotCache> = None;
        let mut out: Vec<SpillItem> = Vec::new();
        let mut next = [0u16; FEED_FLUSH_CAP];
        while !stop.load(Relaxed) {
            let mut bytes = 0usize;
            {
                let mut g = iter.lock().unwrap();
                while batch.len() < 512
                    && bytes < (1 << 18)
                    && let Some(seq) = g.next()
                {
                    bytes += seq.as_ref().len();
                    batch.push(seq);
                }
            }
            if batch.is_empty() {
                break;
            }
            if hot.is_none() {
                hot = Some(HotCache::new());
                out.reserve_exact(FEED_FLUSH_CAP);
            }
            let cache = hot.as_mut().unwrap();
            for seq in batch.drain(..) {
                let Ok(toks) = proc_fn(seq.as_ref()).map_err(|e| {
                    *err.lock().unwrap() = Some(e);
                    stop.store(true, Relaxed);
                }) else {
                    return;
                };
                for w in toks {
                    let h = rs.hash_one(w.as_str());
                    let item = match cache.push(w, h) {
                        CacheSpill::Hit => continue,
                        CacheSpill::Evicted(eh, cs, cnt) => (eh, cs, cnt),
                        CacheSpill::Bypass(eh, raw) => (eh, CompactString::from(raw), 1),
                    };
                    out.push(item);
                    if out.len() == FEED_FLUSH_CAP {
                        flush(&mut out, &mut next);
                    }
                }
            }
        }
        if let Some(cache) = hot {
            cache.drain(|eh, cs, cnt| {
                out.push((eh, cs, cnt));
                if out.len() == FEED_FLUSH_CAP {
                    flush(&mut out, &mut next);
                }
            });
        }
        if !out.is_empty() {
            flush(&mut out, &mut next);
        }
    });

    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    Ok(finish_tables(shards.map(|m| m.into_inner().unwrap())))
}

pub(super) fn intern_token(
    s: &str,
    w2id: &mut VocabMap,
    id2w: &mut Vec<CompactString>,
) -> Result<(u32, bool)> {
    if let Some(&id) = w2id.get(s) {
        return Ok((id, true));
    }
    if id2w.len() >= ((1 << 30) - 1) {
        return Err(BpeTrainerError::VocabularyTooLarge.into());
    }
    let (id, cs) = (id2w.len() as u32, CompactString::from(s));
    id2w.push(cs.clone());
    w2id.insert(cs, id);
    Ok((id, false))
}

fn prog_step(
    tr: &BpeTrainer,
    pb: Option<&ProgressBar>,
    cur: usize,
    total: usize,
    msg: &'static str,
    done: Option<bool>,
) {
    if let (Some(bar), Some(is_done)) = (pb, done) {
        bar.set_length(total as u64);
        if is_done {
            bar.finish();
            println!();
        } else {
            bar.set_message(msg);
            bar.reset();
        }
    }
    if tr.progress_format == ProgressFormat::JsonLines {
        eprintln!(r#"{{"stage":"{msg}","current":{cur},"total":{total}}}"#);
    }
}

/// Paged Unicode character accumulator (`0x1100` 256-codepoint pages allocated on demand).
/// Iterating `for_each` visits seen codepoints in naturally sorted scalar order.
struct CharCounter {
    dir: Vec<u16>,
    pages: Vec<(u8, u64)>,
}

impl CharCounter {
    fn new() -> Self {
        Self {
            dir: vec![0u16; 0x1100],
            pages: vec![(0u8, 0u64); 256],
        }
    }

    fn slot_mut(&mut self, code: usize) -> &mut (u8, u64) {
        let hi = code >> 8;
        if self.dir[hi] == 0 {
            self.dir[hi] = (self.pages.len() >> 8) as u16;
            self.pages.resize(self.pages.len() + 256, (0, 0));
        }
        &mut self.pages[((self.dir[hi] as usize) << 8) + (code & 255)]
    }

    fn get(&self, ch: char) -> (u8, u64) {
        let code = ch as usize;
        let page = self.dir[code >> 8] as usize;
        if page == 0 {
            (0, 0)
        } else {
            self.pages[(page << 8) + (code & 255)]
        }
    }

    fn for_each(&self, mut f: impl FnMut(usize, u8, u64)) {
        for (pg, &off) in self.dir.iter().enumerate() {
            if off == 0 {
                continue;
            }
            let base = (off as usize) << 8;
            for (low, &(mask, freq)) in self.pages[base..base + 256].iter().enumerate() {
                if mask != 0 || freq != 0 {
                    f((pg << 8) | low, mask, freq);
                }
            }
        }
    }
}

trait Slot: Copy + Eq + Into<u32> + Send + Sync + 'static {
    const SEP: Self;
    const SPAN: u32;
    fn of(id: u32) -> Self;
    fn widen_u32(self) -> u32;
}

impl Slot for u16 {
    const SEP: Self = SEP16;
    const SPAN: u32 = SPAN16;
    #[inline(always)]
    fn of(id: u32) -> Self {
        id as u16
    }
    #[inline(always)]
    fn widen_u32(self) -> u32 {
        if self == SEP16 {
            SEP32
        } else if u32::from(self) >= SPAN16 {
            SPAN32 | u32::from(self & SEP16)
        } else {
            u32::from(self)
        }
    }
}

impl Slot for u32 {
    const SEP: Self = SEP32;
    const SPAN: u32 = SPAN32;
    #[inline(always)]
    fn of(id: u32) -> Self {
        id
    }
    #[inline(always)]
    fn widen_u32(self) -> u32 {
        self
    }
}

#[inline(always)]
fn span_at<T: Slot>(tok: &[T], i: usize) -> usize {
    match tok.get(i + 1) {
        Some(&next) if next.into() >= T::SPAN => (next.into() & (T::SPAN - 1)) as usize,
        _ => 1,
    }
}

#[inline(always)]
fn span_ok(sum: usize, max_len: usize) -> bool {
    max_len >= 2 && (sum <= 2 || sum < max_len)
}

#[inline(always)]
fn advance_run(runs: &[(u32, u64)], idx: &mut usize, pos: u32) -> (u64, u32) {
    if pos >= runs[*idx + 1].0 {
        let step = runs[*idx + 1..].partition_point(|x| x.0 <= pos);
        *idx += if pos < runs[*idx + 2].0 { 1 } else { step };
    }
    (runs[*idx].1, runs[*idx + 1].0)
}

#[inline(always)]
fn role_idx(byte_idx: usize, ch: char, word_bytes: usize, shift: usize) -> usize {
    usize::from(shift != 0)
        * (usize::from(byte_idx > 0) | (usize::from(byte_idx + ch.len_utf8() == word_bytes) << 1))
}

#[inline(always)]
fn word_ids<'a>(s: &'a str, cmap: &'a [u32], shift: usize) -> impl Iterator<Item = u32> + 'a {
    let len = s.len();
    s.char_indices().filter_map(move |(b, c)| {
        cmap.get(((c as usize) << shift) | role_idx(b, c, len, shift))
            .copied()
            .filter(|&id| id != SEP32)
    })
}

fn sep_cuts<T: Slot>(slots: &[T], lo: usize, hi: usize, ways: usize) -> Vec<usize> {
    let (mut cuts, span) = (vec![lo], (hi - lo) as u64);
    for k in 1..ways {
        let x = (lo + (span * k as u64 / ways as u64) as usize).max(*cuts.last().unwrap() + 1);
        if let Some(sub) = slots.get(x..hi)
            && let Some(p) = sub.iter().position(|&v| v == T::SEP)
        {
            cuts.push(x + p);
        }
    }
    if *cuts.last().unwrap() < hi {
        cuts.push(hi);
    }
    cuts
}

#[derive(Clone, Copy)]
struct HeavyWord {
    weight: u64,
    loc: WordLoc,
    len_or_off: u32,
}

struct CorpusLayout<'a> {
    pos: usize,
    heavy_end: usize,
    heavy: Vec<HeavyWord>,
    segs: &'a [(usize, usize, usize)],
    sing_slots: &'a [usize],
    cmap: &'a [u32],
    shift: usize,
    runs: Vec<(u32, u64)>,
    max_token_len: usize,
}

/// Contiguous boundary-tagged token plane with RLE word weights and in-place compaction.
struct Corpus<T: Slot> {
    slots: Vec<T>,
    cuts: Vec<usize>,
    runs: Vec<(u32, u64)>,
    max_token_len: usize,
    dead_slots: usize,
}

impl<T: Slot> Corpus<T> {
    fn from_words<W: WordStore>(words: &W, layout: CorpusLayout<'_>) -> Self {
        let CorpusLayout {
            pos,
            heavy_end,
            heavy,
            segs,
            sing_slots,
            cmap,
            shift,
            runs,
            max_token_len,
        } = layout;
        let workers = rayon::current_num_threads().max(1);
        let mut slots = vec![T::SEP; pos];
        let (heavy_out, sing_out) = slots[1..pos].split_at_mut(heavy_end - 1);
        if !heavy.is_empty() {
            let chunk_sz = heavy.len().div_ceil(workers * 4).max(64);
            let mut tasks = Vec::new();
            let mut rest = heavy_out;
            for hc in heavy.chunks(chunk_sz).rev() {
                let (head, tail) = rest.split_at_mut(hc[0].len_or_off as usize - 1);
                tasks.push((hc, tail));
                rest = head;
            }
            assert!(rest.is_empty());
            tasks.into_par_iter().with_max_len(1).for_each(|(hc, out)| {
                let mut j = 0;
                for hw in hc {
                    let (word, _) = words.entry(hw.loc);
                    for id in word_ids(word, cmap, shift) {
                        out[j] = T::of(id);
                        j += 1;
                    }
                    j += 1;
                }
                assert_eq!(j, out.len());
            });
        }
        drop(heavy);
        if !sing_out.is_empty() {
            let mut tasks = Vec::new();
            let mut rest = sing_out;
            for (seg_i, &need) in sing_slots.iter().enumerate() {
                if need > 0 {
                    let (head, tail) = rest.split_at_mut(need);
                    tasks.push((segs[seg_i], head));
                    rest = tail;
                }
            }
            assert!(rest.is_empty());
            tasks
                .into_par_iter()
                .with_max_len(1)
                .for_each(|((si, lo, hi), out)| {
                    let mut j = 0;
                    for idx in lo..hi {
                        if j == out.len() {
                            break;
                        }
                        let (word, wt) = words.entry(WordLoc::new(si, idx as u32));
                        if wt != 1 {
                            continue;
                        }
                        let start = j;
                        for id in word_ids(word, cmap, shift) {
                            out[j] = T::of(id);
                            j += 1;
                        }
                        if j - start >= 2 {
                            j += 1;
                        } else if j > start {
                            out[start] = T::SEP;
                            j = start;
                        }
                    }
                    assert_eq!(j, out.len());
                });
        }
        let ways = if workers > 1 {
            (workers * 4).min((pos >> 15).clamp(1, SHARDS))
        } else {
            1
        };
        let cuts = sep_cuts(&slots, 0, pos, ways);
        Self {
            slots,
            cuts,
            runs,
            max_token_len,
            dead_slots: 0,
        }
    }

    fn scan_slice(
        &self,
        slice: &[T],
        base: usize,
        mut f: impl FnMut(u32, u32, u32, u64) -> Result<()>,
    ) -> Result<()> {
        if self.max_token_len < 2 {
            return Ok(());
        }
        let (mut r_idx, mut run_end, mut wt) = (0usize, 0u32, 0u64);
        let (mut prev, mut prev_p, mut prev_s, mut i) = (SEP32, 0usize, 0usize, 1usize);
        while i < slice.len() {
            let v = slice[i];
            if v == T::SEP {
                (prev, i) = (SEP32, i + 1);
                continue;
            }
            let (cur, cs) = (v.into(), span_at(slice, i));
            if prev != SEP32 && span_ok(prev_s + cs, self.max_token_len) {
                let gp = (base + prev_p) as u32;
                if gp >= run_end {
                    (wt, run_end) = advance_run(&self.runs, &mut r_idx, gp);
                }
                f(prev, cur, gp, wt)?;
            }
            (prev, prev_p, prev_s, i) = (cur, i, cs, i + cs);
        }
        Ok(())
    }

    /// Two-stage parallel in-place physical compaction: collapses multi-slot `SPAN` tokens back
    /// to 1 slot, drops finished 1-token words (0 remaining pairs), and releases dead RSS.
    fn compact_in_place(&mut self, workers: usize, force: bool) -> bool {
        let len = self.slots.len();
        if self.max_token_len != usize::MAX || len <= 2 || self.dead_slots == 0 {
            return false;
        }
        if !force && (self.dead_slots < len / 3 || self.dead_slots < 65_536) {
            return false;
        }
        let ways = if workers > 1 && len >= (1 << 19) {
            workers * 2
        } else {
            1
        };
        let mut rec_cuts = vec![1usize];
        let body = (len - 1) as u64;
        for k in 1..ways {
            let x = (1 + (body * k as u64 / ways as u64) as usize).max(*rec_cuts.last().unwrap());
            if let Some(sub) = self.slots.get(x..len)
                && let Some(d) = sub.iter().position(|&v| v == T::SEP)
            {
                let end_excl = x + d + 1;
                if end_excl > *rec_cuts.last().unwrap() && end_excl < len {
                    rec_cuts.push(end_excl);
                }
            }
        }
        if *rec_cuts.last().unwrap() < len {
            rec_cuts.push(len);
        }

        let runs_ref = &self.runs[..];
        let compact_chunk = |c_lo: usize, chunk: &mut [T]| -> (usize, Vec<(u32, u64)>) {
            let mut r_idx = runs_ref
                .partition_point(|x| (x.0 as usize) <= c_lo)
                .saturating_sub(1);
            let (mut read, mut write) = (0usize, 0usize);
            let mut local_runs: Vec<(u32, u64)> = Vec::new();
            while read < chunk.len() {
                if chunk[read] == T::SEP {
                    read += 1;
                    continue;
                }
                let (wt, _) = advance_run(runs_ref, &mut r_idx, (c_lo + read) as u32);
                let word_out = write;
                let mut cur = read;
                while chunk[cur] != T::SEP {
                    let (id, step) = (chunk[cur], span_at(chunk, cur));
                    chunk[write] = id;
                    write += 1;
                    cur += step;
                }
                if write - word_out >= 2 {
                    if local_runs.last().map(|r| r.1) != Some(wt) {
                        local_runs.push((word_out as u32, wt));
                    }
                    chunk[write] = T::SEP;
                    write += 1;
                } else {
                    write = word_out;
                }
                read = cur + 1;
            }
            (write, local_runs)
        };

        let chunk_n = rec_cuts.len() - 1;
        let results = if chunk_n <= 1 {
            let (w_len, lr) = compact_chunk(1, &mut self.slots[1..len]);
            vec![(1, w_len, lr)]
        } else {
            let mut parts = Vec::with_capacity(chunk_n);
            let mut rest = &mut self.slots[1..len];
            let mut prev = 1usize;
            for &end in &rec_cuts[1..] {
                let (head, tail) = rest.split_at_mut(end - prev);
                parts.push((prev, head));
                rest = tail;
                prev = end;
            }
            parts
                .into_par_iter()
                .map(|(c_lo, ch)| {
                    let (w_len, lr) = compact_chunk(c_lo, ch);
                    (c_lo, w_len, lr)
                })
                .collect()
        };

        let mut total_write = 1usize;
        let mut new_runs: Vec<(u32, u64)> = Vec::new();
        for (c_lo, w_len, lr) in results {
            for (local_off, wt) in lr {
                let gp = (total_write + local_off as usize) as u32;
                if new_runs.last().map(|r| r.1) != Some(wt) {
                    new_runs.push((gp, wt));
                }
            }
            if w_len > 0 && c_lo != total_write {
                self.slots.copy_within(c_lo..c_lo + w_len, total_write);
            }
            total_write += w_len;
        }
        if new_runs.is_empty() {
            new_runs.push((1, 0));
        }
        new_runs.push((u32::MAX, 0));
        self.slots.truncate(total_write);
        let cut_ways = if workers > 1 {
            (workers * 4).min((total_write >> 15).clamp(1, SHARDS))
        } else {
            1
        };
        self.cuts = sep_cuts(&self.slots, 0, total_write, cut_ways);
        self.runs = new_runs;
        self.dead_slots = 0;
        true
    }

    fn into_u32(mut self, workers: usize) -> Corpus<u32> {
        self.compact_in_place(workers, true);
        let slots: Vec<u32> = self.slots.into_par_iter().map(T::widen_u32).collect();
        Corpus {
            slots,
            cuts: self.cuts,
            runs: self.runs,
            max_token_len: self.max_token_len,
            dead_slots: self.dead_slots,
        }
    }
}

fn pack_pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

fn unpack_pair(k: u64) -> Pair {
    ((k >> 32) as u32, k as u32)
}

fn shard_of(k: u64) -> usize {
    (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

fn shard_bit(k: u64) -> (usize, u64) {
    let h = (k ^ (k >> 32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    let m = (1u64 << ((h >> 51) & 63)) | (1u64 << ((h >> 45) & 63));
    (((h >> 57) as usize) & 127, m)
}

fn cm_slots(k: u64, mask: usize) -> [usize; 3] {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let (b, x) = (((h >> 32) as usize) & (mask & !63), h as usize);
    [b | (x & 63), b | ((x >> 8) & 63), b | ((x >> 16) & 63)]
}

/// Shared lock-free Conservative-Update `AtomicU8` 3-hash Count-Min Sketch (`1x` memory
/// independent of thread count, hardware atomic max updates, range-proven indexing).
struct CountMin {
    cells: Vec<AtomicU8>,
    mask: usize,
}

impl CountMin {
    fn build<T: Slot>(c: &Corpus<T>, vocab_len: u32, wm: u8) -> Self {
        let (len, iv, n) = (c.slots.len(), vocab_len as usize, c.cuts.len() - 1);
        if wm < 2 || iv.saturating_mul(iv).min(len) <= 4_096 || len < (1 << 18) {
            return Self {
                cells: Vec::new(),
                mask: 0,
            };
        }
        let cm_len = (len >> 2).next_power_of_two().clamp(1 << 18, 1 << 24);
        let mask = cm_len - 1;
        let cells: Vec<AtomicU8> = (0..cm_len).map(|_| AtomicU8::new(0)).collect();
        let table = &cells[..mask + 1];
        let update = |l: u32, r: u32, wt: u64| -> Result<()> {
            let [h1, h2, h3] = cm_slots(pack_pair(l, r), mask);
            let (c1, c2, c3) = (&table[h1 & mask], &table[h2 & mask], &table[h3 & mask]);
            let lo = c1.load(Relaxed).min(c2.load(Relaxed)).min(c3.load(Relaxed));
            if lo < wm {
                let next = lo.saturating_add(wt.min(255) as u8);
                if c1.load(Relaxed) < next {
                    c1.fetch_max(next, Relaxed);
                }
                if c2.load(Relaxed) < next {
                    c2.fetch_max(next, Relaxed);
                }
                if c3.load(Relaxed) < next {
                    c3.fetch_max(next, Relaxed);
                }
            }
            Ok(())
        };
        if rayon::current_num_threads() <= 1 || n <= 1 {
            let _ = c.scan_slice(&c.slots, 0, |l, r, _, wt| update(l, r, wt));
        } else {
            (0..n).into_par_iter().with_max_len(1).for_each(|i| {
                let (lo, hi) = (c.cuts[i], c.cuts[i + 1]);
                let _ = c.scan_slice(&c.slots[lo..hi], lo, |l, r, _, wt| update(l, r, wt));
            });
        }
        Self { cells, mask }
    }

    #[inline(always)]
    fn may_reach(&self, key: u64, wm: u8) -> bool {
        if self.cells.is_empty() {
            return true;
        }
        let table = &self.cells[..self.mask + 1];
        let [h1, h2, h3] = cm_slots(key, self.mask);
        table[h1 & self.mask].load(Relaxed) >= wm
            && table[h2 & self.mask].load(Relaxed) >= wm
            && table[h3 & self.mask].load(Relaxed) >= wm
    }
}

#[inline(always)]
fn write_var(dst: &mut [u8], mut v: u32) -> usize {
    let mut i = 0;
    while v >= 0x80 {
        (dst[i], v, i) = ((v as u8) | 0x80, v >> 7, i + 1);
    }
    dst[i] = v as u8;
    i + 1
}

#[inline(always)]
fn put_var(dst: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        dst.push((v as u8) | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}

#[inline(always)]
fn zz_enc(prev: u32, cur: u32) -> u32 {
    let d = i64::from(cur) - i64::from(prev);
    ((d << 1) ^ (d >> 63)) as u32
}

#[inline(always)]
fn add_u32(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&e| e <= u32::MAX as usize)
        .ok_or_else(|| BpeTrainerError::CorpusTooLarge.into())
}

/// Inverted-list handle:
/// - `0[3] <= 2`: `0[3]` raw `u32` positions stored inline in `0[0..2]`.
/// - `0[3] >= 16`: `[byte_offset, byte_len, last_pos, byte_cap]` inside `PosArena`.
#[derive(Clone, Copy, Default)]
struct PosSpan([u32; 4]);

#[derive(Default)]
struct PairEntry {
    count: AtomicU64,
    span: PosSpan,
}

type PMap = AHashMap<u64, PairEntry>;

#[derive(Default)]
struct PosArena {
    buf: Vec<u8>,
    dead_bytes: usize,
}

impl PosArena {
    fn free(&mut self, PosSpan([off, _, _, cap]): PosSpan) {
        if cap >= 16 && (off + cap) as usize == self.buf.len() {
            self.buf.truncate(off as usize);
        } else if cap >= 16 {
            self.dead_bytes += cap as usize;
        }
    }

    fn decode_into(&self, PosSpan([w0, w1, _, cap]): PosSpan, out: &mut Vec<u32>) {
        out.clear();
        if cap <= 2 {
            out.extend_from_slice(&[w0, w1][..cap as usize]);
            return;
        }
        let bytes = &self.buf[w0 as usize..(w0 + w1) as usize];
        out.reserve((bytes.len() >> 1).max(3));
        let (mut i, mut gp, mut first) = (0usize, 0i64, true);
        while i < bytes.len() {
            let (mut z, mut sh) = (0u32, 0);
            while bytes[i] >= 0x80 {
                (z, sh, i) = (z | (u32::from(bytes[i] & 0x7F) << sh), sh + 7, i + 1);
            }
            (z, i) = (z | (u32::from(bytes[i]) << sh), i + 1);
            let d = i64::from(z >> 1) ^ -i64::from(z & 1);
            (gp, first) = (if first { i64::from(z) } else { gp + d }, false);
            out.push(gp as u32);
        }
    }

    fn take(&mut self, span: PosSpan) -> Vec<u32> {
        let mut out = Vec::new();
        self.decode_into(span, &mut out);
        self.free(span);
        out
    }

    fn append(
        &mut self,
        PosSpan(sp): &mut PosSpan,
        bytes: &[u8],
        lgp: u32,
        exact: bool,
    ) -> Result<()> {
        let (off, olen, ocap) = if sp[3] < 16 {
            (usize::MAX, 0, 0)
        } else {
            (sp[0] as usize, sp[1] as usize, sp[3] as usize)
        };
        let nl = add_u32(olen, bytes.len())?;
        if nl <= ocap {
            self.buf[off + olen..off + nl].copy_from_slice(bytes);
            (sp[1], sp[2]) = (nl as u32, lgp);
            return Ok(());
        }
        let cap = if exact {
            nl.max(16)
        } else {
            let grow = if ocap >= 128 {
                nl + (nl >> 3)
            } else if ocap >= 64 {
                nl + (nl >> 2)
            } else {
                nl + (nl >> 1)
            };
            grow.max(ocap + 8).max(16).min(u32::MAX as usize)
        };
        let (clen, is_tail) = (self.buf.len(), ocap > 0 && off + ocap == self.buf.len());
        let dst = if is_tail { off } else { clen };
        let end = add_u32(clen, if is_tail { cap - ocap } else { cap })?;
        if end > self.buf.capacity() {
            let c = self.buf.capacity();
            let step = if c >= (1 << 20) {
                c >> 3
            } else if c >= (1 << 18) {
                c >> 2
            } else {
                c >> 1
            };
            let target = (c + step).max(end).max(4096).min(u32::MAX as usize);
            self.buf.reserve_exact(target - clen);
        }
        self.buf.resize(end, 0);
        if !is_tail && olen > 0 {
            self.buf.copy_within(off..off + olen, dst);
        }
        if !is_tail {
            self.dead_bytes += ocap;
        }
        self.buf[dst + olen..dst + nl].copy_from_slice(bytes);
        *sp = [dst as u32, nl as u32, lgp, cap as u32];
        Ok(())
    }

    #[inline(always)]
    fn push(&mut self, span: &mut PosSpan, gp: u32) -> Result<()> {
        let sp = &mut span.0;
        if sp[3] < 2 {
            (sp[sp[3] as usize], sp[3]) = (gp, sp[3] + 1);
            return Ok(());
        }
        let (off, len) = (sp[0] as usize, sp[1] as usize);
        if sp[3] >= 16 && len + 5 <= sp[3] as usize {
            let k = write_var(&mut self.buf[off + len..off + len + 5], zz_enc(sp[2], gp));
            (sp[1], sp[2]) = ((len + k) as u32, gp);
            return Ok(());
        }
        let (mut tmp, mut l) = ([0u8; 16], 0);
        if sp[3] == 2 {
            l += write_var(&mut tmp, sp[0]);
            l += write_var(&mut tmp[l..], zz_enc(sp[0], sp[1]));
            (sp[2], sp[3]) = (sp[1], 0);
        }
        l += write_var(&mut tmp[l..], zz_enc(sp[2], gp));
        self.append(span, &tmp[..l], gp, false)
    }

    fn extend_deltas(
        &mut self,
        span: &mut PosSpan,
        deltas: &[Delta],
        add_n: usize,
        exact: bool,
        pool: &[Stripe],
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        if span.0[3] < 16 && (span.0[3] as usize) + add_n <= 2 {
            for d in deltas {
                if d.len == 1 {
                    self.push(span, d.off)?;
                } else if d.len > 1 {
                    let stripe = &pool[(d.order & 0xFFFF) as usize];
                    let off = d.off as usize;
                    for &gp in &stripe.born_positions[off..off + d.len as usize] {
                        self.push(span, gp)?;
                    }
                }
            }
            return Ok(());
        }
        scratch.clear();
        let sp = span.0;
        let mut last = match sp[3] {
            0 => None,
            1 => {
                put_var(scratch, sp[0]);
                Some(sp[0])
            }
            2 => {
                put_var(scratch, sp[0]);
                put_var(scratch, zz_enc(sp[0], sp[1]));
                Some(sp[1])
            }
            _ => Some(sp[2]),
        };
        let mut enc = |gp: u32| {
            put_var(scratch, last.map_or(gp, |prev| zz_enc(prev, gp)));
            last = Some(gp);
        };
        for d in deltas {
            if d.len == 1 {
                enc(d.off);
            } else if d.len > 1 {
                let stripe = &pool[(d.order & 0xFFFF) as usize];
                let off = d.off as usize;
                for &gp in &stripe.born_positions[off..off + d.len as usize] {
                    enc(gp);
                }
            }
        }
        if span.0[3] < 16 {
            span.0[3] = 0;
        }
        self.append(span, scratch, last.unwrap(), exact)
    }

    fn compact(&mut self, pairs: &mut PMap, keep_slack: bool) {
        let mut ord: Vec<(u32, u64)> = pairs
            .iter()
            .filter(|(_, e)| e.span.0[3] >= 16)
            .map(|(&k, e)| (e.span.0[0], k))
            .collect();
        ord.sort_unstable_by_key(|x| x.0);
        let mut w = 0usize;
        for (_, key) in ord {
            let sp = &mut pairs.get_mut(&key).unwrap().span.0;
            let (o, l, old_cap) = (sp[0] as usize, sp[1] as usize, sp[3] as usize);
            let cap = if keep_slack {
                (l + (l >> 3) + 4).max(16).min(old_cap)
            } else {
                l.max(16)
            };
            if o != w {
                self.buf.copy_within(o..o + l, w);
            }
            (*sp, w) = ([w as u32, l as u32, sp[2], cap as u32], w + cap);
        }
        self.buf.truncate(w);
        self.dead_bytes = 0;
    }
}

#[derive(Clone, Copy)]
struct Delta {
    key: u64,
    diff: i64,
    off: u32,
    len: u32,
    order: u32,
}

struct Shard {
    bloom: [u64; 128],
    pairs: PMap,
    arena: PosArena,
    pending: Vec<Delta>,
    heap_staging: Vec<HeapItem>,
    scratch: Vec<u8>,
    compact_waterline: usize,
}

impl Shard {
    fn new() -> Self {
        Self {
            bloom: [0; 128],
            pairs: PMap::new(),
            arena: PosArena::default(),
            pending: Vec::new(),
            heap_staging: Vec::new(),
            scratch: Vec::new(),
            compact_waterline: 1 << 14,
        }
    }

    fn reset_for_scan(&mut self, only: Option<u32>) {
        if let Some(cid) = only {
            let arena = &mut self.arena;
            self.pairs.retain(|&k, entry| {
                let (l, r) = unpack_pair(k);
                let keep = l != cid && r != cid;
                if !keep {
                    arena.free(entry.span);
                }
                keep
            });
        } else {
            self.bloom = [0; 128];
            self.pairs.clear();
            self.arena.buf.clear();
            self.arena.dead_bytes = 0;
            self.pending.clear();
            self.heap_staging.clear();
        }
    }

    fn sweep(&mut self, wm: u64, emit: bool, force_compact: bool) {
        self.bloom = [0; 128];
        if emit {
            self.heap_staging.clear();
        }
        let (bloom, pairs, arena, out) = (
            &mut self.bloom,
            &mut self.pairs,
            &mut self.arena,
            &mut self.heap_staging,
        );
        pairs.retain(|&k, entry| {
            let c = *entry.count.get_mut();
            if c < wm {
                arena.free(entry.span);
                return false;
            }
            let (bi, m) = shard_bit(k);
            bloom[bi] |= m;
            if emit {
                out.push((c, Reverse(k)));
            }
            true
        });
        if force_compact
            || (arena.dead_bytes > (arena.buf.len() >> 3) && arena.dead_bytes > (1 << 14))
        {
            arena.compact(pairs, false);
        }
        if arena.buf.capacity() > arena.buf.len() + (1 << 14) {
            arena
                .buf
                .shrink_to(arena.buf.len() + (arena.buf.len() >> 4));
        }
        let pl = pairs.len();
        if pairs.capacity() > (pl + 64) * 2 {
            pairs.shrink_to(pl + (pl >> 2));
        }
        let step = if arena.buf.len() >= (1 << 19) {
            arena.buf.len() >> 2
        } else {
            arena.buf.len() >> 1
        };
        self.compact_waterline = (arena.buf.len() + step).max(1 << 14);
    }

    #[inline(always)]
    fn ingest(&mut self, key: u64, gp: u32, wt: u64) -> Result<()> {
        if self.arena.buf.len() + 32 > self.arena.buf.capacity()
            && self.arena.dead_bytes > (self.arena.buf.len() >> 4)
            && self.arena.dead_bytes > (1 << 15)
        {
            self.arena.compact(&mut self.pairs, true);
        }
        let entry = self.pairs.entry(key).or_default();
        let cur = *entry.count.get_mut();
        let sum = cur
            .checked_add(wt)
            .filter(|&s| s <= i64::MAX as u64)
            .ok_or(BpeTrainerError::PairCountOverflow)?;
        *entry.count.get_mut() = sum;
        self.arena.push(&mut entry.span, gp)?;
        let blen = self.arena.buf.len();
        let thresh = if blen >= (1 << 20) {
            blen >> 3
        } else {
            blen >> 2
        };
        if self.arena.dead_bytes > thresh && self.arena.dead_bytes > (1 << 15) {
            self.arena.compact(&mut self.pairs, true);
        }
        Ok(())
    }

    fn commit(
        &mut self,
        wm: u64,
        exact_new: bool,
        collided: Option<u32>,
        pool: &[Stripe],
    ) -> Result<bool> {
        self.heap_staging.clear();
        let n = self.pending.len();
        if n == 0 {
            return Ok(false);
        }
        if n > 1 {
            self.pending.sort_unstable_by_key(|d| (d.key, d.order));
        }
        let (mut refresh, mut i) = (false, 0usize);
        while i < n {
            let (start, key) = (i, self.pending[i].key);
            let (mut signed, mut add_n) = (0i128, 0usize);
            while i < n && self.pending[i].key == key {
                let d = self.pending[i];
                signed += i128::from(d.diff);
                add_n += d.len as usize;
                i += 1;
            }
            let mut is_new = false;
            if !self.pairs.contains_key(&key) {
                let (x, y) = unpack_pair(key);
                refresh |= collided.is_some_and(|c| wm > 1 && signed > 0 && (x == c || y == c));
                if signed < i128::from(wm) || add_n == 0 {
                    continue;
                }
                let (bi, m) = shard_bit(key);
                self.bloom[bi] |= m;
                self.pairs.insert(key, PairEntry::default());
                is_new = true;
            }
            let entry = self.pairs.get_mut(&key).unwrap();
            let prev = *entry.count.get_mut();
            let next = i128::from(prev) + signed;
            if next < i128::from(wm) {
                let old = self.pairs.remove(&key).unwrap();
                self.arena.free(old.span);
            } else {
                let total =
                    i64::try_from(next).map_err(|_| BpeTrainerError::PairCountOverflow)? as u64;
                *entry.count.get_mut() = total;
                if add_n > 0 {
                    self.arena.extend_deltas(
                        &mut entry.span,
                        &self.pending[start..i],
                        add_n,
                        exact_new && is_new,
                        pool,
                        &mut self.scratch,
                    )?;
                }
                if total > prev {
                    self.heap_staging.push((total, Reverse(key)));
                }
            }
        }
        trim_vec(&mut self.pending, 512);
        trim_vec(&mut self.scratch, 1024);
        let len = self.arena.buf.len();
        if (self.arena.dead_bytes > (len >> 2) && len > (1 << 15)) || len > self.compact_waterline {
            self.sweep(wm, false, true);
        }
        Ok(refresh)
    }
}

#[derive(Clone, Copy)]
struct NeighborGroup {
    tag: u32,
    head: u32,
    born_count: u32,
    removed_weight: u64,
    born_weight: u64,
}

struct Rule {
    pair: Pair,
    new_id: u32,
    pos: Vec<u32>,
}

struct Stripe {
    id: u32,
    order_tag: u32,
    group_map: Vec<u32>,
    groups: Vec<NeighborGroup>,
    links: Vec<(u32, u32)>,
    born_positions: Vec<u32>,
    dirty_shards: u64,
    outbox: Vec<Vec<Delta>>,
    merged_slots: usize,
}

impl Stripe {
    fn new(id: u32) -> Self {
        Self {
            id,
            order_tag: 0,
            group_map: Vec::new(),
            groups: Vec::new(),
            links: Vec::new(),
            born_positions: Vec::new(),
            dirty_shards: 0,
            outbox: vec![Vec::new(); SHARDS],
            merged_slots: 0,
        }
    }

    #[inline(always)]
    fn emit(&mut self, key: u64, diff: i64, off: u32, len: u32) {
        let s = shard_of(key);
        self.dirty_shards |= 1u64 << s;
        self.outbox[s].push(Delta {
            key,
            diff,
            off,
            len,
            order: self.order_tag,
        });
    }

    #[inline(always)]
    fn record_neighbor(&mut self, side: usize, nbr: u32, wt: u64, born_pos: Option<u32>) {
        let tag = (nbr << 1) | (side as u32);
        let slot = &mut self.group_map[tag as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push(NeighborGroup {
                tag,
                head: u32::MAX,
                born_count: 0,
                removed_weight: 0,
                born_weight: 0,
            });
        }
        let g = &mut self.groups[*slot as usize];
        g.removed_weight += wt;
        if let Some(gp) = born_pos {
            let link_idx = self.links.len() as u32;
            self.links.push((gp, g.head));
            g.head = link_idx;
            g.born_count += 1;
            g.born_weight += wt;
        }
    }

    fn merge<T: Slot>(
        &mut self,
        (tok, base): (&mut [T], usize),
        (runs, max_len, shards): (&[(u32, u64)], usize, &[Shard]),
        (pair, id, min_born, batch_min_id): (Pair, u32, u64, u32),
        occ: &[u32],
    ) {
        let (x0, y0, ta, tb) = (pair.0, pair.1, T::of(pair.0), T::of(pair.1));
        let (mut min_pos, mut r_idx, mut run_end, mut wt) = (0usize, 0usize, 0u32, 0u64);
        for &gp in occ {
            let p = gp as usize - base;
            if p < min_pos || tok[p] != ta {
                continue;
            }
            let sa = span_at(tok, p);
            let q = p + sa;
            let sb = span_at(tok, q);
            if tok.get(q) != Some(&tb) || !span_ok(sa + sb, max_len) {
                continue;
            }
            let (sid, after) = (sa + sb, q + sb);
            min_pos = after;
            self.merged_slots += 1;
            if gp >= run_end {
                (wt, run_end) = advance_run(runs, &mut r_idx, gp);
            }
            let vl = tok[p - 1];
            if vl != T::SEP {
                let vlu = vl.into();
                let ls = if vlu >= T::SPAN {
                    (vlu & (T::SPAN - 1)) as usize
                } else {
                    1
                };
                let left_id = if vlu >= T::SPAN {
                    tok[p - ls].into()
                } else {
                    vlu
                };
                if span_ok(ls + sa, max_len) {
                    let bp = span_ok(ls + sid, max_len).then_some(gp - ls as u32);
                    self.record_neighbor(0, left_id, wt, bp);
                }
            }
            let vr = tok.get(after).copied().unwrap_or(T::SEP);
            if vr != T::SEP {
                let (right_id, rs) = (vr.into(), span_at(tok, after));
                if span_ok(sb + rs, max_len) {
                    let bp = span_ok(sid + rs, max_len).then_some(gp);
                    self.record_neighbor(1, right_id, wt, bp);
                }
            }
            let tag = T::of(T::SPAN | (sid as u32));
            tok[q] = T::of(T::SPAN);
            (tok[p + 1], tok[after - 1], tok[p]) = (tag, tag, T::of(id));
        }

        for i in 0..self.groups.len() {
            let g = self.groups[i];
            self.group_map[g.tag as usize] = u32::MAX;
            let (nbr, is_left) = (g.tag >> 1, (g.tag & 1) == 0);
            let (x, y) = if is_left { (nbr, x0) } else { (y0, nbr) };
            if g.removed_weight != 0 && (x, y) != (x0, y0) {
                let key = pack_pair(x, y);
                if x == id || y == id || x >= batch_min_id || y >= batch_min_id {
                    self.emit(key, -(g.removed_weight as i64), 0, 0);
                } else {
                    let sh = &shards[shard_of(key)];
                    let (bi, m) = shard_bit(key);
                    if (sh.bloom[bi] & m) == m
                        && let Some(entry) = sh.pairs.get(&key)
                    {
                        entry.count.fetch_sub(g.removed_weight, Relaxed);
                    }
                }
            }
            if g.born_count > 0 && g.born_weight >= min_born {
                let (u, v) = if is_left { (nbr, id) } else { (id, nbr) };
                let key = pack_pair(u, v);
                if g.born_count == 1 {
                    self.emit(key, g.born_weight as i64, self.links[g.head as usize].0, 1);
                } else {
                    let off = self.born_positions.len() as u32;
                    let mut head = g.head;
                    while head != u32::MAX {
                        let (pos, next) = self.links[head as usize];
                        self.born_positions.push(pos);
                        head = next;
                    }
                    self.born_positions[off as usize..].reverse();
                    self.emit(key, g.born_weight as i64, off, g.born_count);
                }
            }
        }
        self.groups.clear();
        self.links.clear();
    }
}

/// Linear two-pointer check testing whether any live occurrence of `left = (l0, m)` and any
/// live occurrence of `right = (m, r1)` share the middle token `m` inside `tok`.
fn shares_middle_token<T: Slot>(
    tok: &[T],
    max_len: usize,
    left: Pair,
    left_pos: &[u32],
    right: Pair,
    right_pos: &[u32],
) -> bool {
    let (tl0, tm, tr1) = (T::of(left.0), T::of(left.1), T::of(right.1));
    let (mut i, mut j) = (0usize, 0usize);
    while i < left_pos.len() && j < right_pos.len() {
        let p_l = left_pos[i] as usize;
        if (right_pos[j] as usize) <= p_l {
            j += 1;
            continue;
        }
        if tok[p_l] != tl0 {
            i += 1;
            continue;
        }
        let sl0 = span_at(tok, p_l);
        let mid = p_l + sl0;
        while j < right_pos.len() && (right_pos[j] as usize) < mid {
            j += 1;
        }
        if j >= right_pos.len() {
            return false;
        }
        if (right_pos[j] as usize) == mid && tok.get(mid) == Some(&tm) {
            let sm = span_at(tok, mid);
            let r_end = mid + sm;
            if span_ok(sl0 + sm, max_len)
                && tok.get(r_end) == Some(&tr1)
                && span_ok(sm + span_at(tok, r_end), max_len)
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

struct PairIndex {
    shards: Vec<Shard>,
    heap: BinaryHeap<HeapItem>,
    stripes: Vec<Stripe>,
    scratch_pos: Vec<u32>,
    min_freq: u64,
    watermark: u64,
}

impl PairIndex {
    fn new(workers: usize, min_freq: u64, watermark: u64) -> Self {
        Self {
            shards: (0..SHARDS).map(|_| Shard::new()).collect(),
            heap: BinaryHeap::new(),
            stripes: (0..workers as u32).map(Stripe::new).collect(),
            scratch_pos: Vec::new(),
            min_freq,
            watermark,
        }
    }

    fn peek(&mut self) -> Option<(Pair, u64)> {
        while let Some(&(est, Reverse(key))) = self.heap.peek() {
            let sh = &mut self.shards[shard_of(key)];
            let cur = sh.pairs.get(&key).map_or(0, |e| e.count.load(Relaxed));
            if cur == est {
                return Some((unpack_pair(key), cur));
            }
            self.heap.pop();
            if cur < self.watermark {
                if let Some(old) = sh.pairs.remove(&key) {
                    sh.arena.free(old.span);
                }
            } else if cur < est {
                self.heap.push((cur, Reverse(key)));
            }
        }
        None
    }

    fn peek_top_positions(&self, out: &mut Vec<u32>) {
        let &(_, Reverse(key)) = self.heap.peek().unwrap();
        let sh = &self.shards[shard_of(key)];
        sh.arena.decode_into(sh.pairs[&key].span, out);
        if !out.is_sorted() {
            out.sort_unstable();
        }
        out.dedup();
    }

    fn discard_top(&mut self) {
        let (_, Reverse(key)) = self.heap.pop().unwrap();
        let sh = &mut self.shards[shard_of(key)];
        let old = sh.pairs.remove(&key).unwrap();
        sh.arena.free(old.span);
    }

    fn pop(&mut self) -> Vec<u32> {
        let (_, Reverse(key)) = self.heap.pop().unwrap();
        let sh = &mut self.shards[shard_of(key)];
        let mut pos = sh.arena.take(sh.pairs.remove(&key).unwrap().span);
        if !pos.is_sorted() {
            pos.sort_unstable();
        }
        pos.dedup();
        pos
    }

    fn flush(&mut self, active: usize, wm: u64, collided: Option<u32>) -> Result<(bool, usize)> {
        let (mut mask, mut total, mut merged_slots) = (0u64, 0usize, 0usize);
        let mut stripe_masks = [0u64; 256];
        for (idx, part) in self.stripes[..active].iter_mut().enumerate() {
            merged_slots += std::mem::take(&mut part.merged_slots);
            let mut m = std::mem::take(&mut part.dirty_shards);
            if idx < stripe_masks.len() {
                stripe_masks[idx] = m;
            }
            mask |= m;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let (src, dst) = (&mut part.outbox[s], &mut self.shards[s].pending);
                total += src.len();
                if dst.is_empty() {
                    std::mem::swap(dst, src);
                } else {
                    dst.append(src);
                }
            }
        }
        if mask == 0 {
            return Ok((false, merged_slots));
        }
        let exact_new = active <= 1;
        let pool = &self.stripes[..active];
        let refresh = if active > 1 && total >= 1_024 && mask.count_ones() >= 4 {
            self.shards
                .par_iter_mut()
                .filter(|s| !s.pending.is_empty())
                .map(|s| s.commit(wm, exact_new, collided, pool))
                .try_reduce(|| false, |a, b| Ok(a || b))?
        } else {
            let mut r = false;
            let mut m = mask;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                r |= self.shards[s].commit(wm, exact_new, collided, pool)?;
            }
            r
        };
        for sh in &mut self.shards {
            self.heap.extend(sh.heap_staging.drain(..));
        }
        for (idx, part) in self.stripes[..active].iter_mut().enumerate() {
            trim_vec(&mut part.born_positions, 1024);
            trim_vec(&mut part.groups, 1024);
            trim_vec(&mut part.links, 1024);
            if idx < stripe_masks.len() {
                let mut m = stripe_masks[idx];
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    trim_vec(&mut part.outbox[s], 512);
                }
            } else {
                part.outbox.iter_mut().for_each(|v| trim_vec(v, 512));
            }
        }
        if self.heap.len() > 32_768 {
            let live: usize = self.shards.iter().map(|s| s.pairs.len()).sum();
            if self.heap.len() > live * 2 + 8_192 {
                let mut hbuf = Vec::with_capacity(live + (live >> 2));
                for s in &mut self.shards {
                    for (&k, e) in &mut s.pairs {
                        let c = *e.count.get_mut();
                        if c >= wm {
                            hbuf.push((c, Reverse(k)));
                        }
                    }
                }
                self.heap = BinaryHeap::from(hbuf);
            }
        }
        Ok((refresh, merged_slots))
    }

    fn scan<T: Slot>(
        &mut self,
        c: &Corpus<T>,
        vocab_len: u32,
        only: Option<u32>,
        prog: Option<(usize, &ProgressBar)>,
    ) -> Result<()> {
        self.shards
            .par_iter_mut()
            .for_each(|s| s.reset_for_scan(only));
        if only.is_none() {
            self.heap.clear();
        }
        let (slots, len, wm) = (&c.slots, c.slots.len(), self.watermark);
        if only.is_none() && len <= 2 {
            return Ok(());
        }
        let (workers, n, wm_u8) = (
            rayon::current_num_threads().max(1),
            c.cuts.len() - 1,
            wm.min(255) as u8,
        );
        let cm = if only.is_none() {
            CountMin::build(c, vocab_len, wm_u8)
        } else {
            CountMin {
                cells: Vec::new(),
                mask: 0,
            }
        };
        let keep = |l: u32, r: u32| {
            if only.is_some_and(|cid| l != cid && r != cid) {
                return None;
            }
            let key = pack_pair(l, r);
            cm.may_reach(key, wm_u8).then_some(key)
        };
        if workers <= 1 || n <= 1 || len < 65_536 {
            c.scan_slice(slots, 0, |l, r, gp, wt| {
                keep(l, r).map_or(Ok(()), |k| self.shards[shard_of(k)].ingest(k, gp, wt))
            })?;
            if let Some((tw, p)) = prog.filter(|x| x.0 > 0) {
                p.inc(tw as u64);
            }
        } else {
            type WaveBuf = (Vec<Vec<(u64, u32, u32)>>, Vec<u64>);
            let (ways, step) = (workers.min(n), (len / 8).clamp(1 << 16, 1 << 19));
            let mut wbs: Vec<WaveBuf> = (0..ways)
                .map(|_| (vec![Vec::new(); SHARDS], Vec::new()))
                .collect();
            let mut w_lo = 0usize;
            while w_lo < len {
                let mut w_hi = (w_lo + step).min(len);
                w_hi += slots[w_hi..]
                    .iter()
                    .position(|&x| x == T::SEP)
                    .unwrap_or(len - w_hi);
                let bds = sep_cuts(slots, w_lo, w_hi, ways);
                let act = bds.len() - 1;
                wbs[..act]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .try_for_each(|(si, wb)| {
                        c.scan_slice(&slots[bds[si]..bds[si + 1]], bds[si], |l, r, gp, wt| {
                            if let Some(k) = keep(l, r) {
                                let wc = if wt < SPAN32 as u64 {
                                    wt as u32
                                } else {
                                    wb.1.push(wt);
                                    SPAN32 | (wb.1.len() as u32 - 1)
                                };
                                wb.0[shard_of(k)].push((k, gp, wc));
                            }
                            Ok(())
                        })
                    })?;
                let wb_slice = &wbs[..act];
                self.shards
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(s, sh)| -> Result<()> {
                        for wb in wb_slice {
                            for &(k, gp, wc) in &wb.0[s] {
                                let wt = if wc < SPAN32 {
                                    u64::from(wc)
                                } else {
                                    wb.1[(wc & SEP32) as usize]
                                };
                                sh.ingest(k, gp, wt)?;
                            }
                        }
                        Ok(())
                    })?;
                for wb in &mut wbs[..act] {
                    wb.0.iter_mut().for_each(Vec::clear);
                    wb.1.clear();
                }
                if let Some((tw, p)) = prog.filter(|x| x.0 > 0) {
                    let (t, l) = (tw as u64, len as u64);
                    p.inc((t * w_hi as u64) / l - (t * w_lo as u64) / l);
                }
                w_lo = w_hi;
            }
        }
        drop(cm);
        self.shards
            .par_iter_mut()
            .for_each(|sh| sh.sweep(wm, true, false));
        let mut hbuf = Vec::with_capacity(self.shards.iter().map(|s| s.heap_staging.len()).sum());
        for sh in &mut self.shards {
            hbuf.extend(std::mem::take(&mut sh.heap_staging));
        }
        self.heap = BinaryHeap::from(hbuf);
        Ok(())
    }

    fn apply<T: Slot>(
        &mut self,
        corpus: &mut Corpus<T>,
        vocab_len: u32,
        rules: &[Rule],
        collided: Option<u32>,
    ) -> Result<()> {
        let workers = rayon::current_num_threads().max(1);
        let occ_n: usize = rules.iter().map(|r| r.pos.len()).sum();
        let par = workers > 1 && corpus.slots.len() >= 16_384 && occ_n >= PAR_OCC_FLOOR;
        let min_born = if par || collided.is_some() {
            1
        } else {
            self.watermark
        };
        let batch_min_id = rules
            .iter()
            .map(|r| r.new_id)
            .min()
            .filter(|_| collided.is_none() && rules.len() > 1)
            .unwrap_or(u32::MAX);

        let active = if !par {
            let ctx = (&corpus.runs[..], corpus.max_token_len, &self.shards[..]);
            let stripe = &mut self.stripes[0];
            stripe.order_tag = stripe.id;
            stripe.group_map.resize(vocab_len as usize * 2, u32::MAX);
            for r in rules {
                if !r.pos.is_empty() {
                    stripe.merge(
                        (&mut corpus.slots, 0),
                        ctx,
                        (r.pair, r.new_id, min_born, batch_min_id),
                        &r.pos,
                    );
                }
            }
            1
        } else {
            let target = (occ_n / 1_024).clamp(2, workers * 2);
            let stride = (occ_n / 256).max(1);
            self.scratch_pos.clear();
            let mut rem = 0usize;
            for r in rules {
                let mut idx = rem;
                while idx < r.pos.len() {
                    self.scratch_pos.push(r.pos[idx]);
                    idx += stride;
                }
                rem = idx - r.pos.len();
            }
            self.scratch_pos.sort_unstable();

            let len = corpus.slots.len();
            let mut cuts = Vec::with_capacity(target + 1);
            cuts.push(0usize);
            if !self.scratch_pos.is_empty() {
                let sn = self.scratch_pos.len();
                for k in 1..target {
                    let q = self.scratch_pos[k * sn / target] as usize;
                    let start = q.max(*cuts.last().unwrap() + 1);
                    if start < len - 1
                        && let Some(d) = corpus.slots[start..len - 1]
                            .iter()
                            .position(|&x| x == T::SEP)
                    {
                        cuts.push(start + d);
                    }
                }
            }
            cuts.push(len);

            let act = cuts.len() - 1;
            while self.stripes.len() < act {
                let id = self.stripes.len() as u32;
                self.stripes.push(Stripe::new(id));
            }

            let mut slices = Vec::with_capacity(act);
            let mut rest = &mut corpus.slots[..];
            for k in 0..act {
                let (c0, c1) = (cuts[k], cuts[k + 1]);
                let (head, tail) = rest.split_at_mut(c1 - c0);
                slices.push((c0, head));
                rest = tail;
            }
            let ctx = (&corpus.runs[..], corpus.max_token_len, &self.shards[..]);
            slices
                .into_par_iter()
                .zip(&mut self.stripes[..act])
                .enumerate()
                .with_max_len(1)
                .for_each(|(si, ((base, slice), stripe))| {
                    stripe.order_tag = ((si as u32) << 16) | stripe.id;
                    stripe.group_map.resize(vocab_len as usize * 2, u32::MAX);
                    let (lo, hi) = (base as u32, (base + slice.len()) as u32);
                    for r in rules {
                        let a = r.pos.partition_point(|&p| p < lo);
                        let sub = &r.pos[a..];
                        let b = sub.partition_point(|&p| p < hi);
                        let sl = &sub[..b];
                        if !sl.is_empty() {
                            stripe.merge(
                                (slice, base),
                                ctx,
                                (r.pair, r.new_id, min_born, batch_min_id),
                                sl,
                            );
                        }
                    }
                });
            act
        };

        let (refresh, merged_slots) = self.flush(active, self.watermark, collided)?;
        corpus.dead_slots += merged_slots;
        if refresh && let Some(cid) = collided {
            self.scan(corpus, vocab_len, Some(cid), None)?;
        }
        Ok(())
    }
}

struct MergeState<'a> {
    w2id: VocabMap,
    id2w: Vec<CompactString>,
    max_span: Vec<u32>,
    merges: Vec<(Pair, u32)>,
    seen_reuse: AHashSet<Pair>,
    seen: Vec<(u32, u32)>,
    gen_id: u32,
    floor: u64,
    watermark: u64,
    exhausted: bool,
    pb: Option<&'a ProgressBar>,
    total_words: usize,
    first_scan_done: bool,
}

fn merge_phase<T: Slot>(
    tr: &BpeTrainer,
    corpus: &mut Corpus<T>,
    st: &mut MergeState<'_>,
    is_u16: bool,
    id_limit: usize,
) -> Result<()> {
    let workers = rayon::current_num_threads().max(1);
    let mut index = PairIndex::new(workers, st.floor, st.watermark);
    if !st.first_scan_done {
        prog_step(tr, st.pb, 0, st.total_words, "Count pairs", Some(false));
        index.scan(
            corpus,
            st.id2w.len() as u32,
            None,
            st.pb.map(|p| (st.total_words, p)),
        )?;
        prog_step(
            tr,
            st.pb,
            st.total_words,
            st.total_words,
            "Count pairs",
            Some(true),
        );
        prog_step(tr, st.pb, 0, tr.vocab_size, "Compute merges", Some(false));
        st.first_scan_done = true;
    } else {
        if corpus.max_token_len == usize::MAX && corpus.dead_slots == 0 {
            st.max_span.fill(1);
        }
        index.scan(corpus, st.id2w.len() as u32, None, None)?;
    }

    let (mut batch, mut look_pos) = (Vec::<Rule>::new(), Vec::<u32>::new());
    let pre = tr.continuing_subword_prefix.as_deref();
    while st.w2id.len() < id_limit {
        batch.clear();
        st.gen_id = st.gen_id.wrapping_add(1);
        if st.gen_id == 0 {
            st.seen.fill((0, 0));
            st.gen_id = 1;
        }
        st.seen.resize(st.id2w.len(), (0, 0));
        let (mut collided, mut added, mut batch_occ) = (None, 0u64, 0usize);
        let (mut need_compact, mut need_promote) = (false, false);

        while st.w2id.len() < id_limit {
            let Some((p, cur_freq)) = index.peek() else {
                break;
            };
            let (i0, i1) = (p.0 as usize, p.1 as usize);
            let cand_span = st.max_span[i0].saturating_add(st.max_span[i1]);
            if is_u16 && cand_span >= SEP16 as u32 {
                if batch.is_empty() {
                    if corpus.max_token_len == usize::MAX && corpus.dead_slots > 0 {
                        need_compact = true;
                    } else {
                        need_promote = true;
                    }
                }
                break;
            }
            let sym_conflict = st.seen[i0].1 == st.gen_id || st.seen[i1].0 == st.gen_id;
            let mut lookahead_ready = false;
            if !batch.is_empty() {
                if p.0 == p.1 {
                    break;
                }
                if sym_conflict {
                    let rem_rules = MAX_LOOKAHEAD_RULES.saturating_sub(batch.len());
                    if workers <= 1
                        || corpus.slots.len() < 65_536
                        || rem_rules == 0
                        || batch_occ >= PAR_OCC_FLOOR
                        || cur_freq > 2_048
                        || batch_occ.saturating_add(rem_rules.saturating_mul(cur_freq as usize))
                            < PAR_OCC_FLOOR
                    {
                        break;
                    }
                    let mut conflict_pos_sum = 0usize;
                    let mut too_large = false;
                    for r in &batch {
                        if r.pair.1 == p.0 || r.pair.0 == p.1 {
                            if r.pos.len() > 1_024 {
                                too_large = true;
                                break;
                            }
                            conflict_pos_sum += r.pos.len();
                        }
                    }
                    if too_large || conflict_pos_sum > 2_048 {
                        break;
                    }
                    index.peek_top_positions(&mut look_pos);
                    if look_pos.len() > 1_024 {
                        break;
                    }
                    let (tok_s, ml) = (&corpus.slots, corpus.max_token_len);
                    let overlaps = batch.iter().any(|r| {
                        (r.pair.1 == p.0
                            && shares_middle_token(tok_s, ml, r.pair, &r.pos, p, &look_pos))
                            || (r.pair.0 == p.1
                                && shares_middle_token(tok_s, ml, p, &look_pos, r.pair, &r.pos))
                    });
                    if overlaps {
                        break;
                    }
                    lookahead_ready = true;
                }
            }

            let (a, b0) = (st.id2w[i0].as_str(), st.id2w[i1].as_str());
            let b_tail = pre.and_then(|pr| b0.strip_prefix(pr)).unwrap_or(b0);
            let mut tok = CompactString::with_capacity(a.len() + b_tail.len());
            tok.push_str(a);
            tok.push_str(b_tail);
            if !batch.is_empty() && st.w2id.contains_key(tok.as_str()) {
                break;
            }
            let pos = if lookahead_ready {
                index.discard_top();
                std::mem::take(&mut look_pos)
            } else {
                index.pop()
            };

            let (id, existed) = intern_token(&tok, &mut st.w2id, &mut st.id2w)?;
            if id as usize == st.max_span.len() {
                st.max_span.push(cand_span);
            } else {
                st.max_span[id as usize] = st.max_span[id as usize].max(cand_span);
            }
            (st.seen[i0].0, st.seen[i1].1) = (st.gen_id, st.gen_id);
            if existed && st.seen_reuse.is_empty() {
                st.seen_reuse
                    .extend(st.merges.iter().map(|&(pair, _)| pair));
            }
            if st.seen_reuse.is_empty() || st.seen_reuse.insert(p) {
                st.merges.push((p, id));
                added += 1;
            }
            batch_occ += pos.len();
            batch.push(Rule {
                pair: p,
                new_id: id,
                pos,
            });
            if p.0 == p.1 || existed {
                collided = existed.then_some(id);
                break;
            }
        }

        if need_promote {
            break;
        }
        if need_compact {
            if corpus.compact_in_place(workers, true) {
                st.max_span.fill(1);
            }
            index.scan(corpus, st.id2w.len() as u32, None, None)?;
            continue;
        }
        if batch.is_empty() {
            if index.watermark <= index.min_freq {
                st.exhausted = true;
                break;
            }
            let rem = tr.vocab_size.saturating_sub(st.w2id.len());
            let sh = 2 + usize::from(rem.saturating_mul(3) > st.merges.len());
            index.watermark = (index.watermark >> sh).max(index.min_freq);
            st.watermark = index.watermark;
            if corpus.compact_in_place(workers, false) {
                st.max_span.fill(1);
            }
            index.scan(corpus, st.id2w.len() as u32, None, None)?;
        } else {
            index.apply(corpus, st.id2w.len() as u32, &batch, collided)?;
            if let Some(bar) = st.pb {
                bar.inc(added);
            }
            prog_step(
                tr,
                st.pb,
                st.merges.len(),
                tr.vocab_size,
                "Compute merges",
                None,
            );
        }
    }
    if workers > 1 {
        std::mem::take(&mut index.shards)
            .into_par_iter()
            .for_each(drop);
    }
    Ok(())
}

fn train_store<W: WordStore>(tr: &BpeTrainer, words: &W, wm0: Option<u64>) -> Result<TrainOut> {
    let shard_n = words.shard_count();
    if shard_n > SHARDS || (0..shard_n).any(|s| words.shard_len(s) >= LOC_INDEX_MASK as usize) {
        return Err(BpeTrainerError::CorpusTooLarge.into());
    }
    let tw: usize = (0..shard_n).map(|s| words.shard_len(s)).sum();
    let chunk = (tw / SHARDS).max(4096);
    let mut segs = Vec::new();
    for s in 0..shard_n {
        let slen = words.shard_len(s);
        let mut lo = 0;
        while lo < slen {
            let hi = (lo + chunk).min(slen);
            segs.push((s, lo, hi));
            lo = hi;
        }
    }

    let show = tr.show_progress && tr.progress_format == ProgressFormat::Indicatif;
    let progress = show.then(|| {
        let p = ProgressBar::new(0);
        let tpl = "[{elapsed_precise}] {msg:<30!} {wide_bar} {pos:<9!}/{len:>9!}";
        p.set_style(ProgressStyle::default_bar().template(tpl).unwrap());
        p
    });
    let pb = progress.as_ref();
    let pre = tr.continuing_subword_prefix.as_deref().unwrap_or("");
    let suf = tr.end_of_word_suffix.as_deref().unwrap_or("");
    let has_affix = !pre.is_empty() || !suf.is_empty();
    let shift = usize::from(has_affix) * 2;
    prog_step(tr, pb, 0, tw, "Tokenize words", Some(false));

    let has_limit = tr.limit_alphabet.is_some();
    let scan_seg = |&(si, lo, hi): &(usize, usize, usize)| {
        let mut cc = CharCounter::new();
        let (mut ss, mut sv, mut hv) = (0usize, 0u64, Vec::new());
        for idx in lo..hi {
            let loc = WordLoc::new(si, idx as u32);
            let (s, wt) = words.entry(loc);
            let mut char_n = 0usize;
            for (bi, c) in s.char_indices() {
                let r = role_idx(bi, c, s.len(), shift);
                let slot = cc.slot_mut(c as usize);
                slot.0 |= 1u8 << r;
                slot.1 = slot.1.saturating_add(wt);
                char_n += 1;
            }
            if !has_limit && wt > 0 && char_n >= 2 {
                if wt == 1 {
                    ss = ss.saturating_add(char_n + 1);
                    sv = sv.saturating_add((char_n - 1) as u64);
                } else {
                    hv.push(HeavyWord {
                        weight: wt,
                        loc,
                        len_or_off: u32::try_from(char_n).unwrap_or(u32::MAX),
                    });
                }
            }
        }
        if let Some(bar) = pb {
            bar.inc((hi - lo) as u64);
        }
        (cc, ss, sv, hv)
    };
    let parts: Vec<_> = segs.par_iter().map(scan_seg).collect();

    let mut counts = CharCounter::new();
    for &c in &tr.initial_alphabet {
        counts.slot_mut(c as usize).0 |= ROLE_INITIAL;
    }
    let mut sing_slots = Vec::with_capacity(if has_limit { 0 } else { segs.len() });
    let mut sing_vol = 0u64;
    let mut heavy = Vec::with_capacity(if has_limit {
        0
    } else {
        parts.iter().map(|p| p.3.len()).sum()
    });
    for (part_cc, ss, sv, mut hv) in parts {
        part_cc.for_each(|code, mask, freq| {
            let dst = counts.slot_mut(code);
            dst.0 |= mask;
            dst.1 = dst.1.saturating_add(freq);
        });
        if !has_limit {
            sing_slots.push(ss);
            sing_vol = sing_vol.saturating_add(sv);
            heavy.append(&mut hv);
        }
    }

    let mut chars = Vec::new();
    counts.for_each(|code, mask, freq| {
        if let Some(ch) = char::from_u32(code as u32) {
            chars.push((ch, mask, freq));
        }
    });
    let truncated = tr.limit_alphabet.is_some_and(|lim| chars.len() > lim);
    if let Some(lim) = tr.limit_alphabet.filter(|_| truncated) {
        if lim > 0 {
            chars.select_nth_unstable_by_key(lim - 1, |&(c, m, f)| {
                let init_c = (m & ROLE_INITIAL) != 0;
                (!init_c, Reverse(if init_c { 0 } else { f }), c as u32)
            });
        }
        chars.truncate(lim);
        for t in &tr.special_tokens {
            let mut it = t.content.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                let (m, f) = counts.get(c);
                if (m & !ROLE_INITIAL) != 0 {
                    chars.push((c, m, f));
                }
            }
        }
        chars.sort_unstable_by_key(|x| x.0 as u32);
        chars.dedup_by_key(|x| x.0);
    }
    drop(counts);

    let dec = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
    let aff = [("", ""), (pre, ""), ("", suf), (pre, suf)];
    let fcap = (chars.len() << shift).saturating_add(tr.special_tokens.len());
    let (mut w2id, mut id2w) = (AHashMap::with_capacity(fcap), Vec::with_capacity(fcap));
    for t in &tr.special_tokens {
        intern_token(&t.content, &mut w2id, &mut id2w)?;
    }
    let clen = chars.last().map_or(0, |x| (x.0 as usize + 1) << shift);
    let (mut cmap, mut utf8, mut buf) = (vec![SEP32; clen], [0u8; 4], String::new());
    for &(c, _, _) in &chars {
        let id = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?.0;
        for (k, &is_dec) in dec[..1 << shift].iter().enumerate() {
            if !is_dec {
                cmap[((c as usize) << shift) | k] = id;
            }
        }
    }
    for (r, &is_dec) in dec[..1 << shift].iter().enumerate().skip(1) {
        if !is_dec {
            continue;
        }
        for &(c, m, _) in &chars {
            if (m & (1 << r)) != 0 {
                buf.clear();
                buf.extend([aff[r].0, c.encode_utf8(&mut utf8), aff[r].1]);
                cmap[((c as usize) << shift) | r] = intern_token(&buf, &mut w2id, &mut id2w)?.0;
            }
        }
    }
    drop(chars);

    if has_limit {
        let sized: Vec<_> = segs
            .par_iter()
            .map(|&(si, lo, hi)| {
                let (mut ss, mut sv, mut hv) = (0usize, 0u64, Vec::new());
                for idx in lo..hi {
                    let loc = WordLoc::new(si, idx as u32);
                    let (w, wt) = words.entry(loc);
                    if wt == 0 {
                        continue;
                    }
                    let char_n = if truncated {
                        word_ids(w, &cmap, shift).count()
                    } else {
                        w.chars().count()
                    };
                    if char_n >= 2 {
                        if wt == 1 {
                            ss = ss.saturating_add(char_n + 1);
                            sv = sv.saturating_add((char_n - 1) as u64);
                        } else {
                            hv.push(HeavyWord {
                                weight: wt,
                                loc,
                                len_or_off: u32::try_from(char_n).unwrap_or(u32::MAX),
                            });
                        }
                    }
                }
                (ss, sv, hv)
            })
            .collect();
        sing_slots.reserve(segs.len());
        heavy.reserve(sized.iter().map(|x| x.2.len()).sum());
        for (ss, sv, mut hv) in sized {
            sing_slots.push(ss);
            sing_vol = sing_vol.saturating_add(sv);
            heavy.append(&mut hv);
        }
    }
    heavy.par_sort_unstable_by_key(|hw| (Reverse(hw.weight), hw.loc));

    let (mut runs, mut pos, mut vol) = (Vec::<(u32, u64)>::new(), 1usize, 0u64);
    for hw in &mut heavy {
        let n = hw.len_or_off as usize;
        vol = vol.saturating_add(((n - 1) as u64).saturating_mul(hw.weight));
        let next = n
            .checked_add(1)
            .and_then(|s| pos.checked_add(s))
            .filter(|&x| x < SPAN32 as usize)
            .ok_or(BpeTrainerError::CorpusTooLarge)?;
        if runs.last().map(|r| r.1) != Some(hw.weight) {
            runs.push((pos as u32, hw.weight));
        }
        (hw.len_or_off, pos) = (pos as u32, next);
    }
    let heavy_end = pos;
    for &ss in &sing_slots {
        pos = pos
            .checked_add(ss)
            .filter(|&x| x < SPAN32 as usize)
            .ok_or(BpeTrainerError::CorpusTooLarge)?;
    }
    if pos > heavy_end {
        vol = vol.saturating_add(sing_vol);
        if runs.last().map(|r| r.1) != Some(1) {
            runs.push((heavy_end as u32, 1));
        }
    }
    runs.push((u32::MAX, 0));

    let (iv, floor) = (id2w.len(), tr.min_frequency.max(1));
    let bgt = tr.vocab_size.saturating_sub(iv);
    let mp = iv.saturating_mul(iv).min(pos);
    let c_div = (mp / bgt.max(1).saturating_mul(8)) as u64;
    let c_wm = if mp > bgt.saturating_mul(16) {
        c_div.min(64)
    } else {
        0
    };
    let v_div = (vol / (bgt.max(1) as u64).saturating_mul(64)).min((pos >> 9) as u64);
    let v_wm = if bgt > 0 { v_div } else { floor };
    let watermark = wm0.unwrap_or(c_wm.max(v_wm)).max(floor);

    let max_token_len = tr.max_token_length.unwrap_or(usize::MAX);
    let workers = rayon::current_num_threads().max(1);
    let max_span = vec![1u32; id2w.len()];
    let mut state = MergeState {
        w2id,
        id2w,
        max_span,
        merges: Vec::new(),
        seen_reuse: AHashSet::new(),
        seen: Vec::new(),
        gen_id: 0,
        floor,
        watermark,
        exhausted: false,
        pb,
        total_words: tw,
        first_scan_done: false,
    };

    let layout = CorpusLayout {
        pos,
        heavy_end,
        heavy,
        segs: &segs,
        sing_slots: &sing_slots,
        cmap: &cmap,
        shift,
        runs,
        max_token_len,
    };
    if state.id2w.len() < SEP16 as usize {
        let mut corpus16 = Corpus::<u16>::from_words(words, layout);
        drop((segs, sing_slots, cmap));
        prog_step(tr, pb, tw, tw, "Tokenize words", Some(true));
        let u16_cap = tr.vocab_size.min(SEP16 as usize);
        merge_phase(tr, &mut corpus16, &mut state, true, u16_cap)?;
        if state.w2id.len() < tr.vocab_size && !state.exhausted {
            let mut corpus32 = corpus16.into_u32(workers);
            merge_phase(tr, &mut corpus32, &mut state, false, tr.vocab_size)?;
        }
    } else {
        let mut corpus32 = Corpus::<u32>::from_words(words, layout);
        drop((segs, sing_slots, cmap));
        prog_step(tr, pb, tw, tw, "Tokenize words", Some(true));
        merge_phase(tr, &mut corpus32, &mut state, false, tr.vocab_size)?;
    }

    drop(state.w2id);
    prog_step(
        tr,
        pb,
        state.merges.len(),
        state.merges.len(),
        "Compute merges",
        Some(true),
    );
    let id2w = state.id2w;
    let tok_str = |id: u32| id2w[id as usize].to_string();
    let out_merges = state
        .merges
        .iter()
        .map(|&(p, _)| (tok_str(p.0), tok_str(p.1)))
        .collect();
    let out_vocab = id2w
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s.into_string(), i as u32))
        .collect();
    Ok((out_vocab, out_merges, tr.special_tokens.clone()))
}

pub(super) fn train(tr: &BpeTrainer, words: &Words, wm0: Option<u64>) -> Result<TrainOut> {
    train_store(tr, words, wm0)
}

pub(super) fn train_map(tr: &BpeTrainer, wc: &AHashMap<CompactString, u64>) -> Result<TrainOut> {
    let borrowed: Vec<(&str, u64)> = wc.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    let chunk_sz = borrowed.len().div_ceil(SHARDS).max(1);
    let chunks: Vec<&[(&str, u64)]> = borrowed.chunks(chunk_sz).collect();
    train_store(tr, &BorrowedMapStore { chunks }, None)
}
