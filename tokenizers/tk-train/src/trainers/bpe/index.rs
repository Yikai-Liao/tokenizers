//! Sharded pair counts, unified initial pair construction, and stripe merge commit.

use super::corpus::{Corpus, SEP, Slot, Slots, WeightRuns, compute_cuts};
use super::positions::{Positions, PositionsBuilder};
use ahash::AHashMap;
use dary_heap::OctonaryHeap;
use rayon::prelude::*;
use std::cmp::Reverse;
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

const SHARDS: usize = 64;
const PARALLEL_OCC: usize = 4096;
const CHUNK_CAP: usize = 1 << 24;

type HeapEntry = (u64, Reverse<u64>);
type Delta = (u64, i64, Positions);
type InitFrag = (u64, u64, Positions);

#[inline(always)]
pub(super) fn pack_pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}
#[inline(always)]
pub(super) fn unpack_pair(k: u64) -> Pair {
    ((k >> 32) as u32, k as u32)
}
#[inline(always)]
fn shard_of(k: u64) -> usize {
    ((k.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize
}

pub(super) struct PairIndex {
    shards: Vec<Shard>,
    heap: OctonaryHeap<HeapEntry>,
    pool: Vec<StripeCollector>,
    floor: u64,
}

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (u64, Positions)>,
    inbox: Vec<Delta>,
    born_map: AHashMap<u64, usize>,
    born_list: Vec<(u64, i64, Vec<Positions>)>,
}

impl PairIndex {
    pub(super) fn build(corpus: &Corpus, min_frequency: u64) -> Result<Self> {
        let floor = min_frequency.max(1);
        let built: Vec<(Shard, Vec<HeapEntry>)> = if corpus.slots.len() <= 2 {
            (0..SHARDS)
                .map(|_| (Shard::default(), Vec::new()))
                .collect()
        } else {
            match &corpus.slots {
                Slots::Narrow(v) => build_initial(v, corpus, floor)?,
                Slots::Wide(v) => build_initial(v, corpus, floor)?,
            }
        };
        let mut shards = Vec::with_capacity(SHARDS);
        let mut heap = OctonaryHeap::with_capacity(built.iter().map(|(_, c)| c.len()).sum());
        for (shard, cands) in built {
            shards.push(shard);
            heap.extend(cands);
        }
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let pool = (0..stripes).map(|_| StripeCollector::default()).collect();
        Ok(Self {
            shards,
            heap,
            pool,
            floor,
        })
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        while let Some(&(cached, Reverse(key))) = self.heap.peek() {
            let cur = self.shards[shard_of(key)]
                .pairs
                .get(&key)
                .map_or(0, |v| v.0);
            if cur < self.floor {
                self.heap.pop();
            } else if cached != cur {
                self.heap.pop();
                self.heap.push((cur, Reverse(key)));
            } else {
                return Some((unpack_pair(key), cur));
            }
        }
        None
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let (_, Reverse(key)) = self.heap.pop().expect("certified head exists");
        let (_, pos) = self.shards[shard_of(key)]
            .pairs
            .remove(&key)
            .expect("certified pair exists");
        (unpack_pair(key), pos)
    }

    pub(super) fn retire(self) {
        let Self { shards, heap, .. } = self;
        drop(heap);
        if rayon::current_num_threads() > 1 {
            shards.into_par_iter().for_each(drop);
        }
    }

    pub(super) fn apply_rules(
        &mut self,
        corpus: &mut Corpus,
        rules: &[(Pair, u32, Positions)],
    ) -> Result<()> {
        let workers = rayon::current_num_threads().max(1);
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let parallel = workers > 1 && total_occ >= PARALLEL_OCC && corpus.cuts.len() > 2;
        let Corpus {
            ref mut slots,
            ref cuts,
            ref weights,
            ref spans,
            max_token_length,
            ..
        } = *corpus;

        let active = match slots {
            Slots::Narrow(v) => run_stripes(
                v,
                cuts,
                weights,
                spans,
                max_token_length,
                rules,
                &mut self.pool,
                parallel,
            ),
            Slots::Wide(v) => run_stripes(
                v,
                cuts,
                weights,
                spans,
                max_token_length,
                rules,
                &mut self.pool,
                parallel,
            ),
        };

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

        let floor = self.floor;
        if active > 1 && mask.count_ones() > 8 {
            let born: Vec<Vec<HeapEntry>> = self
                .shards
                .par_iter_mut()
                .map(|sh| {
                    if sh.inbox.is_empty() {
                        Ok(Vec::new())
                    } else {
                        sh.commit(floor)
                    }
                })
                .collect::<Result<_>>()?;
            born.into_iter().for_each(|list| self.heap.extend(list));
        } else {
            let mut m = mask;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                self.heap.extend(self.shards[s].commit(floor)?);
            }
        }
        Ok(())
    }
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
        col.slots
            .iter_mut()
            .for_each(|v| v.resize(spans.len(), u32::MAX));
        let (lo, hi) = (base as u32, (base + s.len()) as u32);
        for &(pair, id, ref pos) in rules {
            merge_stripe(
                s,
                base,
                spans,
                weights,
                max_len,
                pair,
                id,
                pos.iter_range(lo, hi),
                col,
            );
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
    slices
        .into_par_iter()
        .zip(&mut pool[..n])
        .for_each(|((base, s), col)| step(s, base, col));
    n
}

fn build_initial<T: Slot>(
    slots: &[T],
    corpus: &Corpus,
    floor: u64,
) -> Result<Vec<(Shard, Vec<HeapEntry>)>> {
    let workers = rayon::current_num_threads().max(1);
    let d = corpus.initial_domain;
    let target = if d <= 256 {
        workers
    } else {
        slots.len().div_ceil(CHUNK_CAP).max(workers)
    };
    let cuts = compute_cuts(slots, 0, slots.len(), target);
    let pieces: Vec<[Vec<InitFrag>; SHARDS]> = cuts
        .windows(2)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|w| count_initial_chunk(&slots[w[0]..w[1]], w[0], &corpus.weights, d))
        .collect::<Result<_>>()?;

    let mut routed: Vec<Vec<InitFrag>> = (0..SHARDS).map(|_| Vec::new()).collect();
    for mut piece in pieces {
        for (s, bucket) in piece.iter_mut().enumerate() {
            routed[s].append(bucket);
        }
    }
    routed
        .into_par_iter()
        .map(|frags| {
            let mut map: AHashMap<u64, usize> = AHashMap::new();
            let mut groups: Vec<(u64, u64, Vec<Positions>)> = Vec::new();
            for (key, count, pos) in frags {
                let idx = *map.entry(key).or_insert_with(|| {
                    let i = groups.len();
                    groups.push((key, 0, Vec::new()));
                    i
                });
                groups[idx].1 = groups[idx]
                    .1
                    .checked_add(count)
                    .ok_or("BPE pair count exceeds u64")?;
                groups[idx].2.push(pos);
            }
            let mut shard = Shard {
                pairs: AHashMap::with_capacity(groups.len()),
                ..Shard::default()
            };
            let mut cands = Vec::with_capacity(groups.len());
            for (key, total, mut parts) in groups {
                if total >= floor {
                    shard
                        .pairs
                        .insert(key, (total, Positions::concat(&mut parts)));
                    cands.push((total, Reverse(key)));
                }
            }
            Ok((shard, cands))
        })
        .collect()
}

fn scan_edges<T: Slot>(
    slice: &[T],
    start: usize,
    weights: &WeightRuns,
    mut visit: impl FnMut(u32, u32, u32, u64) -> Result<()>,
) -> Result<()> {
    let (bound, mut run_end, mut wt) = ((start + slice.len()) as u32, 0u32, 1u64);
    for i in 1..slice.len().saturating_sub(1) {
        let (l, r) = (slice[i], slice[i + 1]);
        if l != T::SEP && r != T::SEP {
            let pos = (start + i) as u32;
            if pos >= run_end {
                (wt, run_end) = weights.run_at(pos, bound);
            }
            visit(l.to_u32(), r.to_u32(), pos, wt)?;
        }
    }
    Ok(())
}

fn count_initial_chunk<T: Slot>(
    slice: &[T],
    start: usize,
    weights: &WeightRuns,
    domain: usize,
) -> Result<[Vec<InitFrag>; SHARDS]> {
    let mut out: [Vec<InitFrag>; SHARDS] = std::array::from_fn(|_| Vec::new());
    if domain <= 256 {
        let mut states: Vec<(u64, PositionsBuilder)> =
            (0..domain * domain).map(|_| Default::default()).collect();
        scan_edges(slice, start, weights, |l, r, pos, wt| {
            let st = &mut states[l as usize * domain + r as usize];
            st.0 = st.0.checked_add(wt).ok_or("BPE pair count exceeds u64")?;
            st.1.push(pos);
            Ok(())
        })?;
        for (idx, (count, mut b)) in states.into_iter().enumerate() {
            if !b.is_empty() {
                let key = pack_pair((idx / domain) as u32, (idx % domain) as u32);
                out[shard_of(key)].push((key, count, b.finish()));
            }
        }
    } else {
        let mut states: AHashMap<u64, (u64, PositionsBuilder)> = AHashMap::new();
        scan_edges(slice, start, weights, |l, r, pos, wt| {
            let st = states.entry(pack_pair(l, r)).or_default();
            st.0 = st.0.checked_add(wt).ok_or("BPE pair count exceeds u64")?;
            st.1.push(pos);
            Ok(())
        })?;
        for (key, (count, mut b)) in states {
            out[shard_of(key)].push((key, count, b.finish()));
        }
    }
    Ok(out)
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
        Self {
            slots: [Vec::new(), Vec::new()],
            groups: Vec::new(),
            shard_mask: 0,
            by_shard: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl StripeCollector {
    #[inline(always)]
    fn record(&mut self, side: usize, nbr: u32, w: u64, born_pos: Option<u32>) {
        let slot = &mut self.slots[side][nbr as usize];
        let gi = if *slot == u32::MAX {
            let gi = self.groups.len() as u32;
            *slot = gi;
            self.groups.push(Group {
                tag: (nbr << 1) | (side as u32),
                rem_w: 0,
                born_w: 0,
                pos: PositionsBuilder::default(),
            });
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
        let mut emit = |k: u64, d: i64, p: Positions| {
            let sh = shard_of(k);
            self.shard_mask |= 1u64 << sh;
            self.by_shard[sh].push((k, d, p));
        };
        for mut g in self.groups.drain(..) {
            let (side, nbr) = ((g.tag & 1) as usize, g.tag >> 1);
            self.slots[side][nbr as usize] = u32::MAX;
            if g.rem_w != 0 {
                emit(
                    if side == 0 {
                        pack_pair(nbr, a)
                    } else {
                        pack_pair(b, nbr)
                    },
                    -(g.rem_w as i64),
                    Positions::default(),
                );
            }
            if !g.pos.is_empty() {
                emit(
                    if side == 0 {
                        pack_pair(nbr, id)
                    } else {
                        pack_pair(id, nbr)
                    },
                    g.born_w as i64,
                    g.pos.finish(),
                );
            }
        }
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
    while len < 16
        && let Some(gp) = iter.next()
    {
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
    fn commit(&mut self, floor: u64) -> Result<Vec<HeapEntry>> {
        let mut active = 0usize;
        for (key, delta, pos) in self.inbox.drain(..) {
            if pos.len() == 0
                && let Some(entry) = self.pairs.get_mut(&key)
            {
                let next = (entry.0 as i64) + delta;
                if next < floor as i64 {
                    self.pairs.remove(&key);
                } else {
                    entry.0 = next as u64;
                }
                continue;
            }
            let bi = *self.born_map.entry(key).or_insert_with(|| {
                let idx = active;
                active += 1;
                if idx == self.born_list.len() {
                    self.born_list.push((key, 0, Vec::new()));
                } else {
                    self.born_list[idx].0 = key;
                    self.born_list[idx].1 = 0;
                }
                idx
            });
            self.born_list[bi].1 += delta;
            if pos.len() > 0 {
                self.born_list[bi].2.push(pos);
            }
        }

        let (mut out, big) = (Vec::new(), active > 16);
        for i in 0..active {
            let (key, signed, ref mut parts) = self.born_list[i];
            if !big {
                self.born_map.remove(&key);
            }
            if signed >= floor as i64 && !parts.is_empty() {
                let total = signed as u64;
                shard_insert(&mut self.pairs, &mut out, key, total, parts);
            }
            parts.clear();
        }
        if big {
            self.born_map.clear();
        }
        Ok(out)
    }
}

#[inline]
fn shard_insert(
    pairs: &mut AHashMap<u64, (u64, Positions)>,
    out: &mut Vec<HeapEntry>,
    key: u64,
    total: u64,
    parts: &mut [Positions],
) {
    pairs.insert(key, (total, Positions::concat(parts)));
    out.push((total, Reverse(key)));
}
