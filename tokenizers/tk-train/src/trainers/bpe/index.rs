//! Monotonic bucket queue, conservative heavy-hitter horizon, and dual-endpoint stripe merges.

use super::corpus::{Corpus, SEP, Slot, Slots, WeightRuns, compute_cuts, scan_live};
use super::positions::{Positions, PositionsBuilder};
use ahash::AHashMap;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

const SHARDS: usize = 64;
const PARALLEL_OCC: usize = 4096;
const DIRECT_BUCKETS: usize = 1 << 16;
const CM_BITS: usize = 22;
const CM_LEN: usize = 1 << CM_BITS;

type Delta = (u64, u64, Positions);

#[inline(always)]
pub(super) fn pack_pair(a: u32, b: u32) -> u64 { (u64::from(a) << 32) | u64::from(b) }
#[inline(always)]
pub(super) fn unpack_pair(k: u64) -> Pair { ((k >> 32) as u32, k as u32) }
#[inline(always)]
fn shard_of(k: u64) -> usize { ((k.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize }
#[inline(always)]
fn cm_buckets(k: u64) -> (usize, usize) {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h >> (64 - CM_BITS)) as usize, ((h >> 20) as usize) & (CM_LEN - 1))
}

struct BucketQueue {
    top: BinaryHeap<(u64, Reverse<u64>)>,
    buckets: Vec<Vec<u64>>,
    ready: Vec<u64>,
    cursor: usize,
}

impl BucketQueue {
    fn new() -> Self {
        Self { top: BinaryHeap::new(), buckets: (0..DIRECT_BUCKETS).map(|_| Vec::new()).collect(), ready: Vec::new(), cursor: 0 }
    }

    fn clear(&mut self) {
        self.top.clear();
        self.ready.clear();
        for b in &mut self.buckets[..=self.cursor.min(DIRECT_BUCKETS - 1)] {
            b.clear();
        }
        self.cursor = 0;
    }

    #[inline]
    fn push(&mut self, key: u64, total: u64) {
        if total >= DIRECT_BUCKETS as u64 {
            self.top.push((total, Reverse(key)));
        } else {
            let b = total as usize;
            if b > self.cursor {
                if !self.ready.is_empty() {
                    self.buckets[self.cursor].append(&mut self.ready);
                }
                self.cursor = b;
            }
            self.buckets[b].push(key);
        }
    }
}

pub(super) struct PairIndex {
    shards: Vec<Shard>,
    queue: BucketQueue,
    pool: Vec<StripeCollector>,
    floor: u64,
    watermark: u64,
}

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (u64, Positions)>,
    inbox: Vec<Delta>,
    born_map: AHashMap<u64, usize>,
    born_list: Vec<(u64, u64, u64, Vec<Positions>)>,
}

impl PairIndex {
    pub(super) fn build(corpus: &Corpus, min_frequency: u64) -> Result<Self> {
        let floor = min_frequency.max(1);
        let watermark = if corpus.slots.len() >= 16_000_000 { 32 } else { 1 }.max(floor);
        Self::build_with_watermark(corpus, floor, watermark)
    }

    pub(super) fn build_with_watermark(corpus: &Corpus, floor: u64, watermark: u64) -> Result<Self> {
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let mut idx = Self {
            shards: (0..SHARDS).map(|_| Shard::default()).collect(),
            queue: BucketQueue::new(),
            pool: (0..stripes).map(|_| StripeCollector::default()).collect(),
            floor,
            watermark: watermark.max(floor),
        };
        idx.populate(corpus)?;
        Ok(idx)
    }

    pub(super) fn advance_watermark(&mut self, corpus: &Corpus) -> Result<bool> {
        if self.watermark <= self.floor {
            return Ok(false);
        }
        self.watermark = (self.watermark >> 3).max(self.floor);
        self.populate(corpus)?;
        Ok(true)
    }

    #[inline]
    fn pair_count(&self, key: u64) -> u64 {
        self.shards[shard_of(key)].pairs.get(&key).map_or(0, |v| v.0)
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        while let Some(&(cached, Reverse(key))) = self.queue.top.peek() {
            let cur = self.pair_count(key);
            if cur == cached {
                return Some((unpack_pair(key), cur));
            }
            self.queue.top.pop();
            if cur >= self.watermark {
                self.queue.push(key, cur);
            }
        }
        let min_b = self.watermark as usize;
        while self.queue.cursor >= min_b && self.queue.cursor < DIRECT_BUCKETS {
            let c = self.queue.cursor;
            if !self.queue.buckets[c].is_empty() {
                for i in 0..self.queue.buckets[c].len() {
                    let key = self.queue.buckets[c][i];
                    let cur = self.pair_count(key);
                    if cur == c as u64 {
                        self.queue.ready.push(key);
                    } else if cur >= self.watermark {
                        self.queue.buckets[cur as usize].push(key);
                    }
                }
                self.queue.buckets[c].clear();
                if self.queue.ready.len() > 1 {
                    self.queue.ready.sort_unstable_by(|a, b| b.cmp(a));
                    self.queue.ready.dedup();
                }
            }
            while let Some(&key) = self.queue.ready.last() {
                let cur = self.pair_count(key);
                if cur == c as u64 {
                    return Some((unpack_pair(key), cur));
                }
                self.queue.ready.pop();
                if cur >= self.watermark {
                    self.queue.buckets[cur as usize].push(key);
                }
            }
            if c == min_b {
                break;
            }
            self.queue.cursor -= 1;
        }
        None
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let key = if let Some(&(_, Reverse(k))) = self.queue.top.peek() {
            self.queue.top.pop();
            k
        } else {
            self.queue.ready.pop().expect("certified bucket head exists")
        };
        let (_, pos) = self.shards[shard_of(key)].pairs.remove(&key).expect("certified pair exists");
        (unpack_pair(key), pos)
    }

    pub(super) fn retire(self) {
        let Self { shards, queue, .. } = self;
        drop(queue);
        if rayon::current_num_threads() > 1 {
            shards.into_par_iter().for_each(drop);
        }
    }

    fn populate(&mut self, corpus: &Corpus) -> Result<()> {
        for sh in &mut self.shards {
            sh.pairs.clear();
        }
        self.queue.clear();
        if corpus.slots.len() <= 2 {
            return Ok(());
        }
        let active = match &corpus.slots {
            Slots::Narrow(v) => populate_typed(v, corpus, &mut self.watermark, self.floor, &mut self.pool)?,
            Slots::Wide(v) => populate_typed(v, corpus, &mut self.watermark, self.floor, &mut self.pool)?,
        };
        self.commit_pool(active)
    }

    pub(super) fn apply_rules(&mut self, corpus: &mut Corpus, rules: &[(Pair, u32, Positions)]) -> Result<()> {
        let workers = rayon::current_num_threads().max(1);
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let parallel = workers > 1 && total_occ >= PARALLEL_OCC && corpus.cuts.len() > 2;
        let Corpus { ref mut slots, ref cuts, ref weights, ref spans, max_token_length } = *corpus;
        let active = match slots {
            Slots::Narrow(v) => run_stripes(v, cuts, weights, spans, max_token_length, rules, &mut self.pool, parallel),
            Slots::Wide(v) => run_stripes(v, cuts, weights, spans, max_token_length, rules, &mut self.pool, parallel),
        };
        self.commit_pool(active)
    }

    fn commit_pool(&mut self, active: usize) -> Result<()> {
        let mut mask = 0u64;
        for part in &mut self.pool[..active] {
            let mut m = std::mem::replace(&mut part.shard_mask, 0);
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
        let wm = self.watermark;
        if active > 1 && mask.count_ones() > 8 {
            let born: Vec<Vec<(u64, u64)>> = self.shards.par_iter_mut().map(|sh| {
                if sh.inbox.is_empty() { Ok(Vec::new()) } else { sh.commit(wm) }
            }).collect::<Result<_>>()?;
            born.into_iter().flatten().for_each(|(k, t)| self.queue.push(k, t));
        } else {
            let mut m = mask;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                for (k, t) in self.shards[s].commit(wm)? {
                    self.queue.push(k, t);
                }
            }
        }
        Ok(())
    }
}

fn populate_typed<T: Slot>(
    slots: &[T],
    corpus: &Corpus,
    watermark: &mut u64,
    floor: u64,
    pool: &mut [StripeCollector],
) -> Result<usize> {
    let dom = corpus.spans.len();
    let max_len = corpus.max_token_length;
    let workers = rayon::current_num_threads().max(1);
    let cuts = if dom <= 256 {
        corpus.cuts.clone()
    } else {
        compute_cuts(slots, 0, slots.len(), workers.min(pool.len()).max(1))
    };
    let n = cuts.len() - 1;

    let sketch: Option<Vec<u16>> = if dom > 256 && *watermark >= 2 && slots.len() >= 1_000_000 {
        let cm = (0..n)
            .into_par_iter()
            .fold(
                || vec![0u16; CM_LEN],
                |mut cm, si| {
                    let (lo, hi) = (cuts[si], cuts[si + 1]);
                    let _ = scan_live(&slots[lo..hi], lo, &corpus.spans, &corpus.weights, max_len, |l, r, _, wt| {
                        let (h1, h2) = cm_buckets(pack_pair(l, r));
                        let add = wt.min(u64::from(u16::MAX)) as u16;
                        cm[h1] = cm[h1].saturating_add(add);
                        if h2 != h1 {
                            cm[h2] = cm[h2].saturating_add(add);
                        }
                        Ok(())
                    });
                    cm
                },
            )
            .reduce(
                || vec![0u16; CM_LEN],
                |mut a, b| {
                    a.iter_mut().zip(b.iter()).for_each(|(x, &y)| *x = x.saturating_add(y));
                    a
                },
            );
        let max_est = u64::from(cm.iter().copied().max().unwrap_or(0));
        if max_est < u64::from(u16::MAX) && max_est < *watermark {
            *watermark = max_est.max(floor);
        }
        (*watermark >= 2).then_some(cm)
    } else {
        None
    };

    let wm_u16 = (*watermark).min(u64::from(u16::MAX)) as u16;
    pool[..n].par_iter_mut().enumerate().try_for_each(|(si, col)| -> Result<()> {
        let (lo, hi) = (cuts[si], cuts[si + 1]);
        if dom <= 256 {
            let mut idx_map = vec![u32::MAX; dom * dom];
            let mut entries: Vec<(u64, u64, PositionsBuilder)> = Vec::new();
            scan_live(&slots[lo..hi], lo, &corpus.spans, &corpus.weights, max_len, |l, r, pos, wt| {
                let cell = &mut idx_map[l as usize * dom + r as usize];
                let ei = if *cell == u32::MAX {
                    let i = entries.len() as u32;
                    *cell = i;
                    entries.push((pack_pair(l, r), 0, PositionsBuilder::default()));
                    i
                } else {
                    *cell
                } as usize;
                entries[ei].1 = entries[ei].1.checked_add(wt).ok_or("BPE pair count exceeds u64")?;
                entries[ei].2.push(pos);
                Ok(())
            })?;
            for (key, count, mut pb) in entries {
                col.emit(key, count, pb.finish());
            }
        } else {
            let mut states: AHashMap<u64, (u64, PositionsBuilder)> = AHashMap::new();
            scan_live(&slots[lo..hi], lo, &corpus.spans, &corpus.weights, max_len, |l, r, pos, wt| {
                let key = pack_pair(l, r);
                if let Some(cm) = &sketch {
                    let (h1, h2) = cm_buckets(key);
                    if cm[h1] < wm_u16 || cm[h2] < wm_u16 {
                        return Ok(());
                    }
                }
                let st = states.entry(key).or_default();
                st.0 = st.0.checked_add(wt).ok_or("BPE pair count exceeds u64")?;
                st.1.push(pos);
                Ok(())
            })?;
            for (key, (count, mut pb)) in states {
                col.emit(key, count, pb.finish());
            }
        }
        Ok(())
    })?;
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
fn run_stripes<T: Slot>(
    buf: &mut [T],
    cuts: &[usize],
    weights: &WeightRuns,
    spans: &[u32],
    max_len: usize,
    rules: &[(Pair, u32, Positions)],
    pool: &mut [StripeCollector],
    parallel: bool,
) -> usize {
    let step = |s: &mut [T], base: usize, col: &mut StripeCollector| {
        col.slots.iter_mut().for_each(|v| v.resize(spans.len(), u32::MAX));
        let (lo, hi) = (base as u32, (base + s.len()) as u32);
        for &(pair, id, ref pos) in rules {
            merge_stripe(s, base, spans, weights, max_len, pair, id, pos.iter_range(lo, hi), col);
        }
    };
    if !parallel {
        step(buf, 0, &mut pool[0]);
        return 1;
    }
    let (mut slices, mut rest) = (Vec::with_capacity(cuts.len() - 1), buf);
    for w in cuts.windows(2) {
        let (h, t) = rest.split_at_mut(w[1] - w[0]);
        slices.push((w[0], h));
        rest = t;
    }
    let n = slices.len();
    slices.into_par_iter().zip(&mut pool[..n]).for_each(|((base, s), col)| step(s, base, col));
    n
}

struct Group {
    tag: u32,
    rem_w: u64,
    born_w: u64,
    pos: PositionsBuilder,
}

pub(super) struct StripeCollector {
    slots: [Vec<u32>; 2],
    groups: Vec<Group>,
    shard_mask: u64,
    by_shard: [Vec<Delta>; SHARDS],
}

impl Default for StripeCollector {
    fn default() -> Self {
        Self { slots: [Vec::new(), Vec::new()], groups: Vec::new(), shard_mask: 0, by_shard: std::array::from_fn(|_| Vec::new()) }
    }
}

impl StripeCollector {
    #[inline(always)]
    fn emit(&mut self, k: u64, w: u64, p: Positions) {
        let sh = shard_of(k);
        self.shard_mask |= 1u64 << sh;
        self.by_shard[sh].push((k, w, p));
    }

    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, w: u64, born_pos: Option<u32>) {
        let slot = &mut self.slots[side][nbr as usize];
        let gi = if *slot == u32::MAX {
            let gi = self.groups.len() as u32;
            *slot = gi;
            self.groups.push(Group { tag: (nbr << 1) | (side as u32), rem_w: 0, born_w: 0, pos: PositionsBuilder::default() });
            gi
        } else {
            *slot
        };
        let g = &mut self.groups[gi as usize];
        g.rem_w += w;
        if let Some(p) = born_pos {
            g.born_w += w;
            g.pos.push(p);
        }
    }

    fn flush_rule(&mut self, (a, b): Pair, id: u32) {
        for i in 0..self.groups.len() {
            let (tag, rem_w, born_w, has_pos) = {
                let g = &self.groups[i];
                (g.tag, g.rem_w, g.born_w, !g.pos.is_empty())
            };
            let (side, nbr) = ((tag & 1) as usize, tag >> 1);
            self.slots[side][nbr as usize] = u32::MAX;
            if rem_w != 0 {
                self.emit(if side == 0 { pack_pair(nbr, a) } else { pack_pair(b, nbr) }, rem_w, Positions::default());
            }
            if has_pos {
                let p = self.groups[i].pos.finish();
                self.emit(if side == 0 { pack_pair(nbr, id) } else { pack_pair(id, nbr) }, born_w, p);
            }
        }
        self.groups.clear();
    }
}

#[inline(always)]
fn prefetch_slot<T>(ptr: *const T) {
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

#[allow(clippy::too_many_arguments)]
fn merge_stripe<T: Slot>(
    tok: &mut [T],
    base: usize,
    spans: &[u32],
    weights: &WeightRuns,
    max_len: usize,
    (a, b): Pair,
    id: u32,
    mut iter: impl Iterator<Item = u32>,
    col: &mut StripeCollector,
) {
    let (a_s, b_s, id_s) = (T::from_u32(a), T::from_u32(b), T::from_u32(id));
    let (sa, sb) = (spans[a as usize] as usize, spans[b as usize] as usize);
    let (sid, bound) = (sa + sb, (base + tok.len()) as u32);
    let (mut min_pos, mut run_end, mut wt) = (0usize, 0u32, 1u64);

    let (mut ring, mut head, mut len) = ([0u32; 16], 0usize, 0usize);
    while len < 16 && let Some(gp) = iter.next() {
        ring[len] = gp;
        len += 1;
    }

    while len > 0 {
        let gp = ring[head];
        if let Some(next_gp) = iter.next() {
            prefetch_slot(tok.as_ptr().wrapping_add(next_gp as usize - base));
            ring[head] = next_gp;
        } else {
            len -= 1;
        }
        head = (head + 1) & 15;

        let p = gp as usize - base;
        if p < min_pos || tok[p] != a_s {
            continue;
        }
        let q = p + sa;
        if tok.get(q) != Some(&b_s) {
            continue;
        }
        let after = q + sb;
        min_pos = after;
        if gp >= run_end {
            (wt, run_end) = weights.run_at(gp, bound);
        }
        let l = tok[p - 1].to_u32();
        if l != SEP {
            let ls = spans[l as usize];
            col.record(0, l, wt, (ls as usize + sid < max_len).then_some(gp - ls));
        }
        let r = tok.get(after).map_or(SEP, |x| x.to_u32());
        if r != SEP {
            let rs = spans[r as usize] as usize;
            col.record(1, r, wt, (sid + rs < max_len).then_some(gp));
        }
        tok[p] = id_s;
        if q + 1 != after {
            tok[q] = T::SEP;
        }
        tok[after - 1] = id_s;
    }
    col.flush_rule((a, b), id);
}

impl Shard {
    fn commit(&mut self, watermark: u64) -> Result<Vec<(u64, u64)>> {
        let mut active = 0usize;
        for i in 0..self.inbox.len() {
            if self.inbox[i].2.len() == 0 {
                continue;
            }
            let (key, w, pos) = std::mem::take(&mut self.inbox[i]);
            let bi = *self.born_map.entry(key).or_insert_with(|| {
                let idx = active;
                active += 1;
                if idx == self.born_list.len() {
                    self.born_list.push((key, 0, 0, Vec::new()));
                } else {
                    self.born_list[idx].0 = key;
                    self.born_list[idx].1 = 0;
                    self.born_list[idx].2 = 0;
                }
                idx
            });
            self.born_list[bi].1 = self.born_list[bi].1.checked_add(w).ok_or("BPE pair count exceeds u64")?;
            self.born_list[bi].3.push(pos);
        }
        for (key, rem, _) in self.inbox.drain(..) {
            if rem == 0 {
                continue;
            }
            if let Some(entry) = self.pairs.get_mut(&key) {
                if entry.0 <= rem || entry.0 - rem < watermark {
                    self.pairs.remove(&key);
                } else {
                    entry.0 -= rem;
                }
            } else if active > 0 && let Some(&bi) = self.born_map.get(&key) {
                self.born_list[bi].2 += rem;
            }
        }

        let (mut out, big) = (Vec::new(), active > 16);
        for i in 0..active {
            let (key, add, sub, ref mut parts) = self.born_list[i];
            if !big {
                self.born_map.remove(&key);
            }
            if add > sub && add - sub >= watermark && !parts.is_empty() {
                let total = add - sub;
                self.pairs.insert(key, (total, Positions::concat(parts)));
                out.push((key, total));
            }
            parts.clear();
        }
        if big {
            self.born_map.clear();
        }
        Ok(out)
    }
}
