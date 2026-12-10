//! Deterministic Strict BPE training engine.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{BpeTrainer, BpeTrainerError, intern_token};
use crate::progress::ProgressBar;
use ahash::{AHashMap, RandomState};
use compact_str::CompactString;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

const SPAN_TAG: u32 = 1 << 31;
const MULTI_TAG: u32 = 1 << 30;
const ID_MASK: u32 = !0 >> 2;
pub(super) const SEP: u32 = ID_MASK;
const BITS: usize = u64::BITS as usize;
const UNICODE_LEN: usize = char::MAX as usize + 1;
const PAGE_BITS: usize = u8::BITS as usize;
const PAGE_LEN: usize = 1 << PAGE_BITS;
const INIT_ALPHA_BIT: u8 = 0x80;
const HOT_LEN: usize = 1 << 13;
const HOT_MASK: u64 = (HOT_LEN as u64) - 1;

pub(super) type Positions = Vec<u32>;
type CountMap = AHashMap<CompactString, u64>;
type FlatDelta = (u64, i64, u32, u32, u32);
type Group = (u32, u32, u32, u64, u64);
type Span = (u32, u32, u32);

fn feed_hasher() -> RandomState {
    let (a, b) = (0x9e37_79b9_7f4a_7c15, 0x517c_c1b7_2722_0a95);
    RandomState::with_seeds(a, b, 0x2545_f491_4f6c_dd1d, 0xbf58_476d_1ce4_e5b9)
}

fn feed_shard(h: u64) -> usize {
    ((h >> 24) as usize) & (BITS - 1)
}

#[derive(Debug, Clone, Default, Eq)]
pub(super) struct Words(pub(super) Vec<CountMap>);

impl PartialEq for Words {
    fn eq(&self, o: &Self) -> bool {
        let (h, single) = (feed_hasher(), o.0.len() == 1);
        let len = |w: &Self| w.0.iter().map(|m| m.len()).sum::<usize>();
        len(self) == len(o)
            && self.0.iter().flatten().all(|(k, v)| {
                let s = if single {
                    0
                } else {
                    feed_shard(h.hash_one(k.as_str()))
                };
                o.0.get(s).is_some_and(|m| m.get(k) == Some(v))
            })
    }
}

impl Serialize for Words {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().flatten())
    }
}

impl<'de> Deserialize<'de> for Words {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        CountMap::deserialize(d).map(|m| Self(if m.is_empty() { Vec::new() } else { vec![m] }))
    }
}

pub(super) fn flatten_words<'a>(words: &'a [CountMap]) -> Vec<(&'a str, u32, u64)> {
    let f = |(w, &c): (&'a CompactString, &'a u64)| (w.as_str(), 0, c);
    if rayon::current_num_threads() <= 1 || words.len() <= 1 {
        words.iter().flatten().map(f).collect()
    } else {
        words
            .par_iter()
            .flat_map_iter(|m| m.iter().map(f))
            .collect()
    }
}

pub(super) fn count_feed<I, S, F>(iterator: I, process: &F) -> Result<Words>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
    F: Fn(&str) -> Result<Vec<String>> + Sync,
{
    let hasher = feed_hasher();
    if rayon::current_num_threads() <= 1 {
        let mut m = CountMap::with_hasher(hasher);
        for seq in iterator {
            for w in process(seq.as_ref())? {
                if let Some(c) = m.get_mut(w.as_str()) {
                    *c += 1;
                } else {
                    m.insert(CompactString::from(w), 1);
                }
            }
        }
        return Ok(Words(if m.is_empty() { Vec::new() } else { vec![m] }));
    }
    let shards: [Mutex<CountMap>; BITS] =
        std::array::from_fn(|_| Mutex::new(CountMap::with_hasher(hasher.clone())));
    let flush = |out: &mut [Vec<(CompactString, u64)>; BITS]| {
        for try_only in [true, false] {
            for (sh, b) in shards.iter().zip(&mut *out) {
                if b.is_empty() {
                    continue;
                }
                let Some(mut m) = (if try_only {
                    sh.try_lock().ok()
                } else {
                    Some(sh.lock().unwrap())
                }) else {
                    continue;
                };
                if m.is_empty() && b.len() > 8 {
                    m.reserve(4096);
                }
                for (cs, c) in b.drain(..) {
                    *m.entry(cs).or_default() += c;
                }
            }
        }
    };
    let (iter, err) = (Mutex::new(iterator.fuse()), Mutex::new(None));
    let stop = AtomicBool::new(false);
    rayon::broadcast(|_| {
        let (mut batch, mut hm, mut hs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut out, mut pend) = ([const { Vec::new() }; BITS], 0usize);
        while !stop.load(Relaxed) {
            {
                let (mut it, mut bytes) = (iter.lock().unwrap(), 0usize);
                for s in it.by_ref() {
                    bytes = bytes.saturating_add(s.as_ref().len());
                    batch.push(s);
                    if batch.len() >= 512 || bytes >= (1 << 18) {
                        break;
                    }
                }
            }
            if batch.is_empty() {
                break;
            }
            if hm.is_empty() {
                hm.resize(HOT_LEN, 0u64);
                hs.resize(HOT_LEN, CompactString::const_new(""));
            }
            for seq in batch.drain(..) {
                let Ok(toks) = process(seq.as_ref()).map_err(|e| {
                    *err.lock().unwrap() = Some(e);
                    stop.store(true, Relaxed);
                }) else {
                    return;
                };
                for w in toks {
                    let h = hasher.hash_one(w.as_str());
                    let i = (h as usize) & (HOT_LEN - 1);
                    let (meta, cnt) = (hm[i], hm[i] & HOT_MASK);
                    if cnt != 0 && ((meta ^ h) & !HOT_MASK) == 0 && hs[i] == w {
                        if cnt < HOT_MASK {
                            hm[i] = meta + 1;
                        } else {
                            out[feed_shard(h)].push((hs[i].clone(), HOT_MASK));
                            (hm[i], pend) = ((h & !HOT_MASK) | 1, pend + 1);
                        }
                    } else {
                        let cs = CompactString::from(w);
                        if cnt == 0 {
                            (hm[i], hs[i]) = ((h & !HOT_MASK) | 1, cs);
                        } else if cnt == 1 || ((h >> 16) & 31) == 0 {
                            let eh = (meta & !HOT_MASK) | (i as u64);
                            out[feed_shard(eh)].push((std::mem::replace(&mut hs[i], cs), cnt));
                            (hm[i], pend) = ((h & !HOT_MASK) | 1, pend + 1);
                        } else {
                            out[feed_shard(h)].push((cs, 1));
                            pend += 1;
                        }
                    }
                    if pend >= 16_384 {
                        flush(&mut out);
                        pend = 0;
                    }
                }
            }
        }
        for (i, (&meta, cs)) in hm.iter().zip(hs).enumerate() {
            if (meta & HOT_MASK) != 0 {
                out[feed_shard((meta & !HOT_MASK) | (i as u64))].push((cs, meta & HOT_MASK));
            }
        }
        flush(&mut out);
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    Ok(Words(
        shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
    ))
}

fn slice_range(s: &[u32], lo: u32, hi: u32) -> &[u32] {
    let a = s.partition_point(|&p| p < lo);
    &s[a..a + s[a..].partition_point(|&p| p < hi)]
}

fn span_at(tok: &[u32], i: usize) -> usize {
    if (tok[i] & MULTI_TAG) == 0 {
        1
    } else {
        (tok[i + 1] & !SPAN_TAG) as usize
    }
}

fn span_ok(sum: usize, max_len: usize) -> bool {
    max_len >= 2 && (sum <= 2 || sum < max_len)
}

#[inline(always)]
fn advance_run(runs: &[(u32, u64)], idx: &mut usize, pos: u32) -> (u64, u32) {
    if pos >= runs[*idx + 1].0 {
        *idx += if pos < runs[*idx + 2].0 {
            1
        } else {
            runs[*idx + 1..].partition_point(|&(s, _)| s <= pos)
        };
    }
    (runs[*idx].1, runs[*idx + 1].0)
}

fn char_role(bi: usize, c: char, end: usize) -> usize {
    usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1)
}

struct PageMap<T>(Vec<u32>, Vec<u32>, Vec<T>, T);

impl<T: Copy> PageMap<T> {
    fn new(max_idx: usize, init: T) -> Self {
        let off = vec![0; max_idx >> PAGE_BITS];
        Self(off, Vec::new(), vec![init; PAGE_LEN], init)
    }
    #[inline(always)]
    fn get(&self, idx: usize) -> T {
        let p = self.0[idx >> PAGE_BITS] as usize;
        // SAFETY: every page index in `self.0` points to a `PAGE_LEN`-sized block inside `self.2`.
        unsafe { *self.2.get_unchecked(p + (idx & (PAGE_LEN - 1))) }
    }
    fn entry_mut(&mut self, idx: usize) -> &mut T {
        let p = idx >> PAGE_BITS;
        if self.0[p] == 0 {
            self.0[p] = self.2.len() as u32;
            self.1.push(p as u32);
            self.2.resize(self.2.len() + PAGE_LEN, self.3);
        }
        &mut self.2[self.0[p] as usize + (idx & (PAGE_LEN - 1))]
    }
    fn for_each(&self, mut f: impl FnMut(usize, T)) {
        for &p in &self.1 {
            let src = self.0[p as usize] as usize;
            for (i, &v) in self.2[src..src + PAGE_LEN].iter().enumerate() {
                f(((p as usize) << PAGE_BITS) + i, v);
            }
        }
    }
}

pub(super) struct Corpus {
    slots: Vec<u32>,
    cuts: Vec<usize>,
    runs: Vec<(u32, u64)>,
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
        if self.max_len < 2 {
            return Ok(());
        }
        let (mut r_idx, mut run_end, mut wt) = (0, 0u32, 0u64);
        let (mut prev, mut prev_p, mut prev_s, mut i) = (SEP, 0usize, 0usize, 1usize);
        while i < slice.len() {
            let v = slice[i];
            if v == SEP {
                (prev, i) = (SEP, i + 1);
                continue;
            }
            let (cur, s) = (v & ID_MASK, span_at(slice, i));
            if prev != SEP && span_ok(prev_s + s, self.max_len) {
                let gp = (start + prev_p) as u32;
                if gp >= run_end {
                    (wt, run_end) = advance_run(&self.runs, &mut r_idx, gp);
                }
                visit(prev, cur, gp, wt)?;
            }
            (prev, prev_p, prev_s, i) = (cur, i, s, i + s);
        }
        Ok(())
    }

    pub(super) fn build(
        tr: &BpeTrainer,
        mut words: Vec<(&str, u32, u64)>,
        progress: &Option<ProgressBar>,
    ) -> Result<(AHashMap<CompactString, u32>, Vec<CompactString>, Self)> {
        let (total_words, workers) = (words.len(), rayon::current_num_threads().max(1));
        let pre = tr.continuing_subword_prefix.as_deref().unwrap_or("");
        let suf = tr.end_of_word_suffix.as_deref().unwrap_or("");
        let has_affix = !pre.is_empty() || !suf.is_empty();
        tr.update_progress(progress, total_words, "Tokenize words");
        let chunk = total_words.div_ceil(workers * 4).max(64);
        let parts: Vec<_> = words
            .par_chunks_mut(chunk)
            .with_max_len(1)
            .map(|slice| {
                let mut ct = PageMap::new(UNICODE_LEN, (0u8, 0u64));
                for (s, len_out, wt) in slice.iter_mut() {
                    let mut n = 0usize;
                    for (bi, c) in s.char_indices() {
                        let e = ct.entry_mut(c as usize);
                        e.0 |= 1u8 << (usize::from(has_affix) * char_role(bi, c, s.len()));
                        (e.1, n) = (e.1.saturating_add(*wt), n + 1);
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
        tr.initial_alphabet
            .iter()
            .for_each(|&c| base_ct.entry_mut(c as usize).0 |= INIT_ALPHA_BIT);
        for ct in parts {
            ct.for_each(|idx, (m, f)| {
                if m != 0 || f != 0 {
                    let e = base_ct.entry_mut(idx);
                    (e.0, e.1) = (e.0 | m, e.1.saturating_add(f));
                }
            });
        }
        base_ct.1.sort_unstable();
        let mut chars = Vec::with_capacity(base_ct.1.len() * 16);
        base_ct.for_each(|idx, (m, f)| {
            if m != 0 || f != 0 {
                chars.extend(char::from_u32(idx as u32).map(|c| (c, m, f)));
            }
        });
        let truncated = tr.limit_alphabet.is_some_and(|lim| chars.len() > lim);
        if let Some(lim) = tr.limit_alphabet.filter(|_| truncated) {
            if lim > 0 {
                chars.select_nth_unstable_by_key(lim - 1, |&(c, m, f)| {
                    let init = (m & INIT_ALPHA_BIT) != 0;
                    (!init, Reverse(if init { 0 } else { f }), c as u32)
                });
            }
            chars.truncate(lim);
            for s in tr.special_tokens.iter().map(|t| t.content.as_str()) {
                if s.chars().count() == 1
                    && let Some(c) = s.chars().next()
                {
                    let (m, f) = base_ct.get(c as usize);
                    if (m & !INIT_ALPHA_BIT) != 0 {
                        chars.push((c, m, f));
                    }
                }
            }
            chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
            chars.dedup_by_key(|x| x.0);
        }
        let shift = usize::from(has_affix) * 2;
        let decorated = [false, !pre.is_empty(), !suf.is_empty(), has_affix];
        let affixes = [("", ""), (pre, ""), ("", suf), (pre, suf)];
        let floor_cap = (chars.len() << shift).saturating_add(tr.special_tokens.len());
        let cap = tr.vocab_size.min(floor_cap.saturating_add(65_536));
        let (mut w2id, mut id2w) = (AHashMap::with_capacity(cap), Vec::with_capacity(cap));
        for t in &tr.special_tokens {
            intern_token(&t.content, &mut w2id, &mut id2w)?;
        }
        let mut cmap = PageMap::new(UNICODE_LEN << shift, SEP);
        let (mut utf8, mut buf) = ([0u8; 4], String::new());
        for &(c, _, _) in &chars {
            let (id, _) = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w)?;
            for (r, &dec) in decorated.iter().enumerate().take(1 << shift) {
                if !dec {
                    *cmap.entry_mut(((c as usize) << shift) | r) = id;
                }
            }
        }
        for (r, _) in decorated.iter().enumerate().skip(1).filter(|&(_, &d)| d) {
            for &(c, mask, _) in &chars {
                if (mask & (1 << r)) != 0 {
                    buf.clear();
                    buf.extend([affixes[r].0, c.encode_utf8(&mut utf8), affixes[r].1]);
                    let id = intern_token(&buf, &mut w2id, &mut id2w)?.0;
                    *cmap.entry_mut(((c as usize) << shift) | r) = id;
                }
            }
        }
        let lookup = |c: char, bi: usize, end: usize| {
            cmap.get(((c as usize) << shift) | if shift == 0 { 0 } else { char_role(bi, c, end) })
        };
        if truncated {
            words
                .par_iter_mut()
                .with_min_len(256)
                .for_each(|(s, n, wt)| {
                    if *wt > 0 && *n >= 2 {
                        let keep = s
                            .char_indices()
                            .filter(|&(b, c)| lookup(c, b, s.len()) != SEP);
                        *n = u32::try_from(keep.count()).unwrap_or(u32::MAX);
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
            let end = n.checked_add(1).and_then(|s| pos.checked_add(s));
            let next = end
                .filter(|&x| x < SPAN_TAG as usize)
                .ok_or(BpeTrainerError::CorpusTooLarge)?;
            pair_volume = pair_volume.saturating_add(((n - 1) as u64).saturating_mul(w.2));
            let wt = if i < heavy { w.2 } else { 1 };
            if runs.last().map(|r| r.1) != Some(wt) {
                runs.push((pos as u32, wt));
            }
            (w.1, pos) = (pos as u32, next);
        }
        runs.push((u32::MAX, 0));
        let mut slots = Vec::with_capacity(pos);
        let spare = slots.spare_capacity_mut();
        spare[0].write(SEP);
        if !words.is_empty() {
            let group = words.len().div_ceil(workers * 4).max(64);
            let (mut slices, mut rest) = (Vec::new(), &mut spare[1..pos]);
            for (i, wc) in words.chunks(group).enumerate() {
                let end = words.get((i + 1) * group).map_or(pos as u32, |x| x.1);
                let (h, t) = rest.split_at_mut((end - wc[0].1) as usize);
                slices.push((wc, h));
                rest = t;
            }
            assert!(rest.is_empty());
            slices
                .into_par_iter()
                .with_max_len(1)
                .for_each(|(wc, out)| {
                    let mut j = 0;
                    for &(s, _, _) in wc {
                        for (bi, c) in s.char_indices() {
                            let id = lookup(c, bi, s.len());
                            if id != SEP {
                                out[j].write(id);
                                j += 1;
                            }
                        }
                        out[j].write(SEP);
                        j += 1;
                    }
                    assert_eq!(j, out.len());
                });
        }
        // SAFETY: `spare[0]` was written and `assert!(rest.is_empty())` plus per-slice
        // `assert_eq!(j, out.len())` prove every slot in `0..pos` is initialized.
        unsafe { slots.set_len(pos) };
        drop(words);
        tr.finalize_progress(progress, total_words, "Tokenize words");
        let target = if workers > 1 {
            (workers * 4).min((pos >> 15).clamp(1, BITS))
        } else {
            1
        };
        let cuts = sep_cuts(&slots, 0, pos, target);
        let max_len = tr.max_token_length.unwrap_or(usize::MAX);
        Ok((
            w2id,
            id2w,
            Self {
                slots,
                cuts,
                runs,
                pair_volume,
                max_len,
            },
        ))
    }
}

fn sep_cuts(slots: &[u32], lo: usize, hi: usize, ways: usize) -> Vec<usize> {
    let (mut cuts, span) = (Vec::with_capacity(ways + 1), (hi - lo) as u64);
    cuts.push(lo);
    for k in 1..ways {
        let x = (lo + (span * k as u64 / ways as u64) as usize).max(*cuts.last().unwrap() + 1);
        if x < hi
            && let Some(p) = slots[x..hi].iter().position(|&v| v == SEP)
            && x + p < hi
        {
            cuts.push(x + p);
        }
    }
    if *cuts.last().unwrap() < hi {
        cuts.push(hi);
    }
    cuts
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

fn shard_bit(k: u64) -> (usize, usize, u64) {
    let h = (k ^ (k >> 32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    let m = (1u64 << ((h >> 51) & 63)) | (1u64 << ((h >> 45) & 63));
    (((h >> 62) as usize) & 3, ((h >> 57) as usize) & 31, m)
}

fn cm_slots(k: u64, mask: usize) -> (usize, usize, usize) {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let b = ((h >> 32) as usize) & (mask & !63);
    (
        b | (h as usize & 63),
        b | ((h >> 8) as usize & 63),
        b | ((h >> 16) as usize & 63),
    )
}

#[derive(Default)]
struct PosArena {
    buf: Vec<MaybeUninit<u32>>,
    dead: usize,
}

#[derive(Default)]
struct Shard {
    bits: [[u64; 32]; 4],
    pairs: AHashMap<u64, (AtomicU64, Span)>,
    pos: PosArena,
    inbox: Vec<FlatDelta>,
    out: Vec<(u64, Reverse<u64>)>,
}

pub(super) struct PairIndex {
    shards: Vec<Shard>,
    heap: BinaryHeap<(u64, Reverse<u64>)>,
    pool: Vec<StripeCollector>,
    init_vocab: u32,
    floor: u64,
    watermark: u64,
}

impl Drop for PairIndex {
    fn drop(&mut self) {
        if rayon::current_num_threads() > 1 {
            std::mem::take(&mut self.shards)
                .into_par_iter()
                .for_each(drop);
        }
    }
}

impl PairIndex {
    pub(super) fn build(
        tr: &BpeTrainer,
        corpus: &Corpus,
        init_vocab: u32,
        init_wm: Option<u64>,
        prog: Option<(usize, &ProgressBar)>,
    ) -> Result<Self> {
        let budget = tr.vocab_size.saturating_sub(init_vocab as usize);
        let (floor, len, iv) = (
            tr.min_frequency.max(1),
            corpus.slots.len(),
            init_vocab as usize,
        );
        let (max_pairs, mut comb_wm, mut vol_wm) = (iv.saturating_mul(iv).min(len), 0, floor);
        if max_pairs > budget.saturating_mul(16) {
            comb_wm = ((max_pairs / budget.max(1).saturating_mul(8)) as u64).min(BITS as u64);
        }
        if budget > 0 {
            let div = if max_pairs > 65_536 { 64 } else { 256 };
            vol_wm =
                (corpus.pair_volume / (budget as u64).saturating_mul(div)).min((len >> 9) as u64);
        }
        let stripes = corpus.cuts.len().saturating_sub(1).max(1) as u16;
        let mut idx = Self {
            shards: (0..BITS).map(|_| Shard::default()).collect(),
            heap: BinaryHeap::new(),
            pool: (0..stripes).map(StripeCollector::new).collect(),
            init_vocab,
            floor,
            watermark: init_wm.unwrap_or(comb_wm.max(vol_wm)).max(floor),
        };
        idx.scan_corpus(corpus, None, prog)?;
        Ok(idx)
    }

    pub(super) fn advance_watermark(
        &mut self,
        corpus: &Corpus,
        done: usize,
        rem: usize,
    ) -> Result<bool> {
        if self.watermark <= self.floor {
            return Ok(false);
        }
        let shift = if rem.saturating_mul(4) <= done {
            1
        } else if rem <= done {
            2
        } else {
            3
        };
        self.watermark = (self.watermark >> shift).max(self.floor);
        self.scan_corpus(corpus, None, None)?;
        Ok(true)
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        while let Some(&(est, Reverse(key))) = self.heap.peek() {
            let sh = &mut self.shards[shard_of(key)];
            let cur = sh.pairs.get(&key).map_or(0, |v| v.0.load(Relaxed));
            if cur == est {
                return Some((unpack_pair(key), cur));
            }
            self.heap.pop();
            if cur < self.watermark {
                if let Some((_, sp)) = sh.pairs.remove(&key) {
                    sh.pos.free(sp);
                }
            } else if cur < est {
                self.heap.push((cur, Reverse(key)));
            }
        }
        None
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let (_, Reverse(key)) = self.heap.pop().unwrap();
        let sh = &mut self.shards[shard_of(key)];
        let (_, sp) = sh.pairs.remove(&key).unwrap();
        let mut pos = match sp.2 {
            0 => Vec::new(),
            1 => vec![sp.0],
            2 => vec![sp.0, sp.1],
            _ => {
                let v = sh.pos.slice(sp).to_vec();
                sh.pos.free(sp);
                v
            }
        };
        if !pos.is_sorted() {
            pos.sort_unstable();
        }
        pos.dedup();
        (unpack_pair(key), pos)
    }

    fn scan_corpus(
        &mut self,
        corpus: &Corpus,
        only: Option<u32>,
        prog: Option<(usize, &ProgressBar)>,
    ) -> Result<()> {
        for sh in &mut self.shards {
            if let Some(cid) = only {
                let (alen, dead) = (sh.pos.buf.len(), &mut sh.pos.dead);
                sh.pairs.retain(|&k, &mut (_, (a, b, l))| {
                    let keep = unpack_pair(k).0 != cid && unpack_pair(k).1 != cid;
                    if !keep && l >= 3 && (a + b) as usize != alen {
                        *dead += b as usize;
                    }
                    keep
                });
            } else {
                sh.bits = [[0; 32]; 4];
                (sh.pairs, sh.pos) = (AHashMap::new(), PosArena::default());
            }
        }
        if only.is_none() {
            self.heap.clear();
            if corpus.slots.len() <= 2 {
                return Ok(());
            }
        }
        let (cuts, len, wm) = (&corpus.cuts, corpus.slots.len(), self.watermark);
        let (n, wm_u8) = (cuts.len() - 1, wm.min(255) as u8);
        let (workers, iv) = (
            rayon::current_num_threads().max(1),
            self.init_vocab as usize,
        );
        let max_cm = 1usize
            << (len.saturating_mul(2) / workers)
                .clamp(1 << 19, 1 << 24)
                .ilog2();
        let mut cm_len = 0;
        if only.is_none() && wm_u8 >= 2 && iv.saturating_mul(iv).min(len) > 65_536 && len >= 1 << 19
        {
            cm_len = (len >> 3).next_power_of_two().clamp(1 << 19, max_cm);
        }
        let (cm_mask, mut cm) = (cm_len.saturating_sub(1), Vec::new());
        if cm_len > 0 {
            let bufs = Mutex::new(Vec::<Vec<u8>>::new());
            (0..n).into_par_iter().with_max_len(1).for_each(|si| {
                let mut b = bufs
                    .lock()
                    .unwrap()
                    .pop()
                    .unwrap_or_else(|| vec![0; cm_len]);
                let _ = corpus.scan_live(
                    &corpus.slots[cuts[si]..cuts[si + 1]],
                    cuts[si],
                    |l, r, _, wt| {
                        let ((h1, h2, h3), add) =
                            (cm_slots(pack_pair(l, r), cm_mask), wt.min(255) as u8);
                        // SAFETY: `cm_slots` masks `h1, h2, h3 <= cm_mask < cm_len == b.len()`.
                        unsafe {
                            let v1 = *b.get_unchecked(h1);
                            if v1 < wm_u8 {
                                *b.get_unchecked_mut(h1) = v1.saturating_add(add);
                            }
                            if h2 != h1 && *b.get_unchecked(h2) < wm_u8 {
                                let p = b.get_unchecked_mut(h2);
                                *p = p.saturating_add(add);
                            }
                            if h3 != h1 && h3 != h2 && *b.get_unchecked(h3) < wm_u8 {
                                let p = b.get_unchecked_mut(h3);
                                *p = p.saturating_add(add);
                            }
                        }
                        Ok(())
                    },
                );
                bufs.lock().unwrap().push(b);
            });
            let mut locals = bufs.into_inner().unwrap();
            if let Some(mut f) = locals.pop() {
                if !locals.is_empty() {
                    f.par_chunks_mut(1 << 16).enumerate().for_each(|(ci, dst)| {
                        for src in &locals {
                            dst.iter_mut()
                                .zip(&src[ci << 16..])
                                .for_each(|(d, &s)| *d = d.saturating_add(s));
                        }
                    });
                }
                cm = f;
            }
        }
        let w_step = if n <= 1 {
            if cm.is_empty() { 1 << 18 } else { 1 << 20 }
        } else if cm.is_empty() {
            1 << 22
        } else {
            1 << 24
        };
        let (mut w_lo, mut single) = (0usize, false);
        while w_lo < len {
            let mut w_hi = (w_lo + w_step).min(len);
            while w_hi < len && corpus.slots[w_hi] != SEP {
                w_hi += 1;
            }
            if w_lo == 0 && w_hi == len {
                single = true;
            }
            let ways = if n <= 1 || w_hi - w_lo < 65_536 { 1 } else { n };
            let bds = sep_cuts(&corpus.slots, w_lo, w_hi, ways);
            let act = bds.len() - 1;
            let min_emit = if single && act == 1 { wm } else { 1 };
            self.pool[..act]
                .par_iter_mut()
                .enumerate()
                .with_max_len(1)
                .try_for_each(|(si, col)| -> Result<()> {
                    let (cur, end) = (bds[si], bds[si + 1]);
                    col.ord = ((si as u32) << 16) | u32::from(col.id);
                    col.links.clear();
                    let mut map = AHashMap::new();
                    corpus.scan_live(&corpus.slots[cur..end], cur, |l, r, pos, wt| {
                        if only.is_some_and(|cid| l != cid && r != cid) {
                            return Ok(());
                        }
                        let key = pack_pair(l, r);
                        if !cm.is_empty() {
                            let (h1, h2, h3) = cm_slots(key, cm_mask);
                            // SAFETY: `cm_slots` masks `h1, h2, h3 <= cm_mask < cm_len == cm.len()`.
                            let ok = unsafe {
                                *cm.get_unchecked(h1) >= wm_u8
                                    && *cm.get_unchecked(h2) >= wm_u8
                                    && *cm.get_unchecked(h3) >= wm_u8
                            };
                            if !ok {
                                return Ok(());
                            }
                        }
                        let idx = col.links.len() as u32;
                        let e: &mut (u64, u32, u32) = map.entry(key).or_insert((0, u32::MAX, 0));
                        let sum = e.0.checked_add(wt).filter(|&s| s <= i64::MAX as u64);
                        e.0 = sum.ok_or(BpeTrainerError::PairCountOverflow)?;
                        col.links.push((pos, e.1));
                        (e.1, e.2) = (idx, e.2 + 1);
                        Ok(())
                    })?;
                    for (k, (c, head, cnt)) in map.drain() {
                        if c >= min_emit {
                            col.emit_chain(k, c as i64, head, cnt);
                        }
                    }
                    col.links = Vec::new();
                    Ok(())
                })?;
            let c_wm = if single { wm } else { 1 };
            self.commit_pool(act, None, (c_wm, single, single && only.is_none()))?;
            if let Some((tw, p)) = prog.filter(|&(tw, _)| tw > 0) {
                let (tw, len64) = (tw as u64, len as u64);
                p.inc((tw * w_hi as u64) / len64 - (tw * w_lo as u64) / len64);
            }
            w_lo = w_hi;
        }
        drop(cm);
        if !single || only.is_some() {
            self.shards.par_iter_mut().for_each(|sh| {
                sh.bits = [[0; 32]; 4];
                sh.out.clear();
                let (pos, bits, out) = (&mut sh.pos, &mut sh.bits, &mut sh.out);
                sh.pairs.retain(|&k, (cnt, sp)| {
                    let c = *cnt.get_mut();
                    if c < wm {
                        pos.free(*sp);
                        false
                    } else {
                        let (bi, bj, m) = shard_bit(k);
                        bits[bi][bj] |= m;
                        out.push((c, Reverse(k)));
                        true
                    }
                });
                if pos.dead > (pos.buf.len() >> 2) && pos.buf.len() > (1 << 16) {
                    pos.compact(&mut sh.pairs);
                }
            });
            let mut buf = Vec::with_capacity(self.shards.iter().map(|s| s.out.len()).sum());
            self.shards.iter_mut().for_each(|s| buf.append(&mut s.out));
            self.heap = BinaryHeap::from(buf);
        }
        self.pool[..n].iter_mut().for_each(|c| {
            c.pos_buf = Vec::new();
            c.by_shard.iter_mut().for_each(|v| v.shrink_to(64));
        });
        Ok(())
    }

    pub(super) fn apply_rules(
        &mut self,
        corpus: &mut Corpus,
        vocab_len: usize,
        rules: &[(Pair, u32, Positions)],
        collided: Option<u32>,
    ) -> Result<()> {
        let (workers, n) = (
            rayon::current_num_threads(),
            corpus.cuts.len().saturating_sub(1),
        );
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let par = workers > 1 && n > 1 && total_occ >= 8_192;
        let ways = if par {
            (total_occ >> 9).max(workers * 2).min(n)
        } else {
            1
        };
        let min_born = if par || collided.is_some() {
            1
        } else {
            self.watermark
        };
        let min_new_id = rules
            .iter()
            .map(|r| r.1)
            .min()
            .filter(|_| collided.is_none() && rules.len() > 1)
            .unwrap_or(u32::MAX);
        let (meta, shards) = ((&corpus.runs[..], corpus.max_len), &self.shards[..]);
        let step = |si: usize, s: &mut [u32], b: usize, col: &mut StripeCollector| {
            col.ord = ((si as u32) << 16) | u32::from(col.id);
            col.map.resize(vocab_len * 2, u32::MAX);
            let (lo, hi) = (b as u32, (b + s.len()) as u32);
            for &(pair, new_id, ref pos) in rules {
                let occ = if par { slice_range(pos, lo, hi) } else { pos };
                if !occ.is_empty() {
                    let cfg = (pair, new_id, min_born, min_new_id);
                    col.merge_stripe((s, b), meta, shards, cfg, occ);
                }
            }
        };
        if !par {
            step(0, &mut corpus.slots, 0, &mut self.pool[0]);
        } else {
            let (mut slices, mut rest) = (Vec::with_capacity(ways), corpus.slots.as_mut_slice());
            for k in 0..ways {
                let (c0, c1) = (corpus.cuts[k * n / ways], corpus.cuts[(k + 1) * n / ways]);
                let (h, t) = rest.split_at_mut(c1 - c0);
                slices.push((c0, h));
                rest = t;
            }
            let it = slices
                .into_par_iter()
                .zip(&mut self.pool[..ways])
                .enumerate();
            it.with_max_len(1)
                .for_each(|(si, ((b, s), col))| step(si, s, b, col));
        }
        if self.commit_pool(ways, collided, (self.watermark, false, true))?
            && let Some(cid) = collided
        {
            self.scan_corpus(corpus, Some(cid), None)?;
        }
        Ok(())
    }

    fn commit_pool(
        &mut self,
        active: usize,
        collided: Option<u32>,
        (wm, exact_new, to_heap): (u64, bool, bool),
    ) -> Result<bool> {
        let (mut mask, mut total) = (0u64, 0usize);
        for part in &mut self.pool[..active] {
            let mut m = std::mem::take(&mut part.mask);
            mask |= m;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let (src, dst) = (&mut part.by_shard[s], &mut self.shards[s].inbox);
                total += src.len();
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
        let (cfg, pool) = ((wm, exact_new, to_heap), &self.pool[..active]);
        let need_refresh = if active > 1 && total >= 1_024 && mask.count_ones() >= 4 {
            self.shards
                .par_iter_mut()
                .filter(|sh| !sh.inbox.is_empty())
                .map(|sh| sh.commit(cfg, collided, pool))
                .try_reduce(|| false, |a, b| Ok(a || b))?
        } else {
            (0..BITS)
                .filter(|&s| (mask & (1 << s)) != 0)
                .try_fold(false, |r, s| {
                    Result::Ok(r | self.shards[s].commit(cfg, collided, pool)?)
                })?
        };
        if to_heap {
            if self.heap.is_empty() {
                let mut buf = Vec::with_capacity(self.shards.iter().map(|s| s.out.len()).sum());
                self.shards.iter_mut().for_each(|s| buf.append(&mut s.out));
                self.heap = BinaryHeap::from(buf);
            } else {
                self.shards
                    .iter_mut()
                    .for_each(|s| self.heap.extend(s.out.drain(..)));
            }
        }
        self.pool[..active]
            .iter_mut()
            .for_each(|p| p.pos_buf.clear());
        Ok(need_refresh)
    }
}

#[derive(Default)]
struct StripeCollector {
    id: u16,
    ord: u32,
    map: Vec<u32>,
    groups: Vec<Group>,
    links: Vec<(u32, u32)>,
    pos_buf: Positions,
    mask: u64,
    by_shard: Vec<Vec<FlatDelta>>,
}

impl StripeCollector {
    fn new(id: u16) -> Self {
        Self {
            id,
            by_shard: vec![Vec::new(); BITS],
            ..Default::default()
        }
    }
    fn push_delta(&mut self, key: u64, diff: i64, off: u32, len: u32) {
        let s = shard_of(key);
        self.mask |= 1 << s;
        self.by_shard[s].push((key, diff, off, len, self.ord));
    }
    #[inline(always)]
    fn emit_chain(&mut self, key: u64, diff: i64, mut head: u32, len: u32) {
        if len == 1 {
            return self.push_delta(key, diff, self.links[head as usize].0, 1);
        }
        let (off, n) = (self.pos_buf.len(), len as usize);
        self.pos_buf.reserve(n);
        let (out, mut i) = (&mut self.pos_buf.spare_capacity_mut()[..n], n);
        while i > 0 {
            i -= 1;
            let (p, next) = self.links[head as usize];
            (out[i], head) = (MaybeUninit::new(p), next);
        }
        // SAFETY: all `n` slots in `out[..n]` were written by the `while i > 0` loop.
        unsafe { self.pos_buf.set_len(off + n) };
        self.push_delta(key, diff, off as u32, len);
    }
    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, weight: u64, born_pos: Option<u32>) {
        let tag = (nbr << 1) | (side as u32);
        let slot = &mut self.map[tag as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push((tag, u32::MAX, 0, 0, 0));
        }
        let g = &mut self.groups[*slot as usize];
        g.3 += weight;
        if let Some(p) = born_pos {
            let idx = self.links.len() as u32;
            self.links.push((p, g.1));
            (g.1, g.2, g.4) = (idx, g.2 + 1, g.4 + weight);
        }
    }
    #[inline]
    fn merge_stripe(
        &mut self,
        (tok, base): (&mut [u32], usize),
        (runs, max_len): (&[(u32, u64)], usize),
        shards: &[Shard],
        ((a, b), id, min_born, min_new_id): (Pair, u32, u64, u32),
        occ: &[u32],
    ) {
        let (mut min_pos, mut r_idx, mut run_end, mut wt) = (0usize, 0, 0u32, 0u64);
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
                (wt, run_end) = advance_run(runs, &mut r_idx, gp);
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
                    let bp = span_ok(ls + sid, max_len).then_some(gp - ls as u32);
                    self.record(0, l, wt, bp);
                }
            }
            let vr = tok.get(after).copied().unwrap_or(SEP);
            if vr != SEP {
                let (r, rs) = (vr & ID_MASK, span_at(tok, after));
                if span_ok(sb + rs, max_len) {
                    self.record(1, r, wt, span_ok(sid + rs, max_len).then_some(gp));
                }
            }
            let sid_tag = (sid as u32) | SPAN_TAG;
            tok[q] = SPAN_TAG;
            (tok[p], tok[p + 1], tok[after - 1]) = (id | MULTI_TAG, sid_tag, sid_tag);
        }
        for i in 0..self.groups.len() {
            let (tag, head, len, removed, born) = self.groups[i];
            self.map[tag as usize] = u32::MAX;
            let (side, nbr) = (tag & 1, tag >> 1);
            let (x, y) = if side == 0 { (nbr, a) } else { (b, nbr) };
            if removed != 0 && (x, y) != (a, b) {
                let k = pack_pair(x, y);
                if x == id || y == id || x >= min_new_id || y >= min_new_id {
                    self.push_delta(k, -(removed as i64), 0, 0);
                } else {
                    let st = &shards[shard_of(k)];
                    let (bi, bj, bmask) = shard_bit(k);
                    if (st.bits[bi][bj] & bmask) == bmask
                        && let Some((cnt, _)) = st.pairs.get(&k)
                    {
                        cnt.fetch_sub(removed, Relaxed);
                    }
                }
            }
            if len > 0 && born >= min_born {
                let (u, v) = if side == 0 { (nbr, id) } else { (id, nbr) };
                self.emit_chain(pack_pair(u, v), born as i64, head, len);
            }
        }
        self.groups.clear();
        self.links.clear();
    }
}

impl PosArena {
    fn free(&mut self, (a, b, l): Span) {
        if l >= 3 {
            if (a + b) as usize == self.buf.len() {
                self.buf.truncate(a as usize);
            } else {
                self.dead += b as usize;
            }
        }
    }

    fn slice(&self, (a, _, l): Span) -> &[u32] {
        let sub = &self.buf[a as usize..a as usize + l as usize];
        // SAFETY: the leading `l` elements of every `l >= 3` span were initialized on write.
        unsafe { std::slice::from_raw_parts(sub.as_ptr().cast(), sub.len()) }
    }

    fn alloc(&mut self, cap: usize) -> Result<u32> {
        let end = self.buf.len().checked_add(cap);
        let off = end
            .filter(|&e| e <= u32::MAX as usize)
            .map(|_| self.buf.len() as u32)
            .ok_or(BpeTrainerError::CorpusTooLarge)?;
        self.buf.reserve(cap);
        // SAFETY: `MaybeUninit<u32>` permits uninitialized elements up to `capacity()`.
        unsafe { self.buf.set_len(off as usize + cap) };
        Ok(off)
    }

    fn write_deltas(dst: &mut [MaybeUninit<u32>], slice: &[FlatDelta], pool: &[StripeCollector]) {
        let mut w = 0;
        for &(_, _, off, len, ord) in slice {
            if len == 1 {
                dst[w].write(off);
                w += 1;
            } else if len > 1 {
                let (o, l) = (off as usize, len as usize);
                let src = &pool[(ord & 63) as usize].pos_buf[o..o + l];
                // SAFETY: `&[u32]` and `&[MaybeUninit<u32>]` share identical layout.
                let raw = unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), l) };
                dst[w..w + l].copy_from_slice(raw);
                w += l;
            }
        }
        debug_assert_eq!(w, dst.len());
    }

    fn extend(
        &mut self,
        sp: &mut Span,
        slice: &[FlatDelta],
        add: usize,
        exact: bool,
        pool: &[StripeCollector],
    ) -> Result<()> {
        let old = sp.2 as usize;
        let new_l = old
            .checked_add(add)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(BpeTrainerError::CorpusTooLarge)?;
        if new_l <= 2 {
            let mut tmp = [MaybeUninit::new(0u32); 2];
            Self::write_deltas(&mut tmp[..add], slice, pool);
            // SAFETY: `tmp` was initialized to `0u32` above.
            let (p0, p1) = unsafe { (tmp[0].assume_init(), tmp[1].assume_init()) };
            *sp = if old == 0 {
                (p0, p1, new_l as u32)
            } else {
                (sp.0, p0, 2)
            };
            return Ok(());
        }
        if old >= 3 && new_l <= sp.1 as usize {
            let w = sp.0 as usize + old;
            Self::write_deltas(&mut self.buf[w..w + add], slice, pool);
            sp.2 = new_l as u32;
            return Ok(());
        }
        let cap = if exact {
            new_l
        } else {
            new_l
                .checked_next_power_of_two()
                .unwrap_or(u32::MAX as usize)
                .min(u32::MAX as usize)
        };
        if old >= 3 && (sp.0 + sp.1) as usize == self.buf.len() {
            let base = sp.0 as usize;
            self.buf.truncate(base + old);
            self.alloc(cap - old)?;
            Self::write_deltas(&mut self.buf[base + old..base + new_l], slice, pool);
            *sp = (sp.0, cap as u32, new_l as u32);
            return Ok(());
        }
        let dst = self.alloc(cap)? as usize;
        if old == 1 {
            self.buf[dst].write(sp.0);
        } else if old == 2 {
            self.buf[dst].write(sp.0);
            self.buf[dst + 1].write(sp.1);
        } else if old >= 3 {
            let src = sp.0 as usize;
            self.buf.copy_within(src..src + old, dst);
            self.dead += sp.1 as usize;
        }
        Self::write_deltas(&mut self.buf[dst + old..dst + new_l], slice, pool);
        *sp = (dst as u32, cap as u32, new_l as u32);
        Ok(())
    }

    fn compact(&mut self, pairs: &mut AHashMap<u64, (AtomicU64, Span)>) {
        let mut ord: Vec<(u32, u64)> = pairs
            .iter()
            .filter(|(_, (_, s))| s.2 >= 3)
            .map(|(&k, &(_, s))| (s.0, k))
            .collect();
        ord.sort_unstable_by_key(|x| x.0);
        let mut w = 0usize;
        for (_, k) in ord {
            let sp = &mut pairs.get_mut(&k).unwrap().1;
            let (o, l) = (sp.0 as usize, sp.2 as usize);
            if o != w {
                self.buf.copy_within(o..o + l, w);
            }
            *sp = (w as u32, sp.2, sp.2);
            w += l;
        }
        self.buf.truncate(w);
        self.buf.shrink_to_fit();
        self.dead = 0;
    }
}

impl Shard {
    fn commit(
        &mut self,
        (wm, exact_new, to_heap): (u64, bool, bool),
        collided: Option<u32>,
        pool: &[StripeCollector],
    ) -> Result<bool> {
        self.out.clear();
        let n = self.inbox.len();
        if n == 0 {
            return Ok(false);
        }
        if n > 1 {
            self.inbox.sort_unstable_by_key(|d| (d.0, d.4));
        }
        let to_u64 = |v: i128| {
            i64::try_from(v)
                .map(|x| x as u64)
                .map_err(|_| BpeTrainerError::PairCountOverflow)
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
            if let Some((cnt, old_sp)) = self.pairs.get_mut(&key) {
                let prev = *cnt.get_mut();
                let next = i128::from(prev) + signed;
                if next < i128::from(wm) {
                    let (_, sp) = self.pairs.remove(&key).unwrap();
                    self.pos.free(sp);
                } else {
                    let total = to_u64(next)?;
                    *cnt.get_mut() = total;
                    if add_len > 0 {
                        self.pos
                            .extend(old_sp, &self.inbox[start..i], add_len, false, pool)?;
                    }
                    if to_heap && total > prev {
                        self.out.push((total, Reverse(key)));
                    }
                }
            } else {
                let (x, y) = unpack_pair(key);
                if collided.is_some_and(|c| wm > 1 && signed > 0 && (x == c || y == c)) {
                    need_refresh = true;
                }
                if signed >= i128::from(wm) && add_len > 0 {
                    let (total, mut sp) = (to_u64(signed)?, (0, 0, 0));
                    self.pos
                        .extend(&mut sp, &self.inbox[start..i], add_len, exact_new, pool)?;
                    if to_heap {
                        let (bi, bj, bmask) = shard_bit(key);
                        self.bits[bi][bj] |= bmask;
                        self.out.push((total, Reverse(key)));
                    }
                    self.pairs.insert(key, (AtomicU64::new(total), sp));
                }
            }
        }
        if self.inbox.capacity() > 1024 {
            self.inbox = Vec::new();
        } else {
            self.inbox.clear();
        }
        if self.pos.dead > (self.pos.buf.len() >> 1) && self.pos.buf.len() > (1 << 16) {
            self.pos.compact(&mut self.pairs);
        }
        Ok(need_refresh)
    }
}
