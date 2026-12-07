//! Exact-bucket monotonic queue, L2 heavy-hitter filter, and LSE lock-free stripe merges.

use super::corpus::{Corpus, RIGHT_TAG, SEP, Slot, WeightRuns, with_slots};
use super::positions::{Positions, PositionsBuilder};
use ahash::AHashMap;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use tk_encode::Result;
use tk_encode::models::bpe::Pair;

const SHARDS: usize = 64;
const PARALLEL_OCC: usize = 4096;
const DIRECT_BUCKETS: usize = 1 << 16;
const CM_BITS: usize = 23;
const CM_LEN: usize = 1 << CM_BITS;

type Delta = (u64, i64, Positions);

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
    (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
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

pub(super) struct PairIndex {
    shards: Vec<Shard>,
    top: BinaryHeap<(u64, Reverse<u64>)>,
    buckets: Vec<Vec<u64>>,
    ready: Vec<u64>,
    cursor: usize,
    pool: Vec<StripeCollector>,
    floor: u64,
    watermark: u64,
}

#[derive(Default)]
struct Shard {
    pairs: AHashMap<u64, (AtomicU64, Positions)>,
    inbox: Vec<Delta>,
}

impl PairIndex {
    pub(super) fn build(corpus: &Corpus, min_frequency: u64, init_wm: Option<u64>) -> Result<Self> {
        let floor = min_frequency.max(1);
        let len = *corpus.cuts.last().unwrap_or(&0);
        let default_wm = if len >= 16_000_000 {
            32
        } else if len >= 2_000_000 {
            16
        } else {
            1
        };
        let stripes = corpus.cuts.len().saturating_sub(1).max(1);
        let mut idx = Self {
            shards: (0..SHARDS).map(|_| Shard::default()).collect(),
            top: BinaryHeap::new(),
            buckets: vec![Vec::new(); DIRECT_BUCKETS],
            ready: Vec::new(),
            cursor: 0,
            pool: (0..stripes)
                .map(|_| StripeCollector {
                    by_shard: (0..SHARDS).map(|_| Vec::new()).collect(),
                    ..Default::default()
                })
                .collect(),
            floor,
            watermark: init_wm.unwrap_or(default_wm).max(floor),
        };
        idx.populate(corpus)?;
        Ok(idx)
    }

    pub(super) fn lower_to_one(&mut self, corpus: &Corpus) -> Result<bool> {
        if self.watermark <= 1 {
            return Ok(false);
        }
        self.watermark = 1;
        self.populate(corpus)?;
        Ok(true)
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
    fn enqueue(&mut self, key: u64, total: u64) {
        if total >= DIRECT_BUCKETS as u64 {
            self.top.push((total, Reverse(key)));
        } else {
            let b = total as usize;
            if b > self.cursor {
                self.buckets[self.cursor].append(&mut self.ready);
                self.cursor = b;
            }
            self.buckets[b].push(key);
        }
    }

    #[inline]
    fn pair_count(&self, key: u64) -> u64 {
        let sh = &self.shards[shard_of(key)];
        sh.pairs
            .get(&key)
            .map_or(0, |v| v.0.load(Ordering::Relaxed))
    }

    #[inline]
    fn demote_or_drop(&mut self, key: u64, cur: u64) {
        if cur >= self.watermark {
            self.enqueue(key, cur);
        } else {
            self.shards[shard_of(key)].pairs.remove(&key);
        }
    }

    pub(super) fn peek_certified(&mut self) -> Option<(Pair, u64)> {
        while let Some(&(cached, Reverse(key))) = self.top.peek() {
            let cur = self.pair_count(key);
            if cur == cached {
                return Some((unpack_pair(key), cur));
            }
            self.top.pop();
            self.demote_or_drop(key, cur);
        }
        let min_b = self.watermark.max(self.floor) as usize;
        while self.cursor >= min_b {
            let c = self.cursor;
            if !self.buckets[c].is_empty() {
                while let Some(key) = self.buckets[c].pop() {
                    let cur = self.pair_count(key);
                    if cur == c as u64 {
                        self.ready.push(key);
                    } else {
                        self.demote_or_drop(key, cur);
                    }
                }
                self.ready.sort_unstable_by(|a, b| b.cmp(a));
                self.ready.dedup();
            }
            while let Some(&key) = self.ready.last() {
                let cur = self.pair_count(key);
                if cur == c as u64 {
                    return Some((unpack_pair(key), cur));
                }
                self.ready.pop();
                self.demote_or_drop(key, cur);
            }
            if c == min_b {
                break;
            }
            self.cursor -= 1;
        }
        None
    }

    pub(super) fn pop_certified(&mut self) -> (Pair, Positions) {
        let key = self
            .top
            .pop()
            .map_or_else(|| self.ready.pop().unwrap(), |(_, Reverse(k))| k);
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
        self.top.clear();
        self.ready.clear();
        for b in &mut self.buckets[..=self.cursor] {
            b.clear();
        }
        self.cursor = 0;
        if *corpus.cuts.last().unwrap_or(&0) <= 2 {
            return Ok(());
        }
        let (wm, p) = (self.watermark, &mut self.pool);
        let active = with_slots!(&corpus.slots, |v| populate_typed(v, corpus, wm, p))?;
        self.commit_pool(active)
    }

    pub(super) fn apply_rules(
        &mut self,
        corpus: &mut Corpus,
        rules: &[(Pair, u32, Positions)],
    ) -> Result<()> {
        let total_occ: usize = rules.iter().map(|(_, _, p)| p.len()).sum();
        let parallel =
            rayon::current_num_threads() > 1 && total_occ >= PARALLEL_OCC && corpus.cuts.len() > 2;
        let Corpus {
            ref mut slots,
            ref cuts,
            ref weights,
            ref spans,
            ref mut occ_spans,
            max_token_length,
        } = *corpus;
        let ctx = MergeCtx {
            spans,
            weights,
            max_len: max_token_length,
            min_born: if parallel || !occ_spans.is_empty() {
                1
            } else {
                self.watermark
            },
            min_new_id: if rules.len() == 1 {
                u32::MAX
            } else {
                rules[0].1
            },
            shards: &self.shards,
        };
        let p = &mut self.pool;
        let active = with_slots!(slots, |v| run_stripes(
            v,
            occ_spans.as_mut_slice(),
            cuts,
            &ctx,
            rules,
            p,
            parallel
        ));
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
        let wm = self.watermark;
        if active > 1 && mask.count_ones() > 8 {
            let born: Vec<_> = self
                .shards
                .par_iter_mut()
                .map(|sh| sh.commit(wm))
                .collect::<Result<_>>()?;
            for (k, t) in born.into_iter().flatten() {
                self.enqueue(k, t);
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

fn populate_typed<T: Slot>(
    slots: &[T],
    corpus: &Corpus,
    watermark: u64,
    pool: &mut [StripeCollector],
) -> Result<usize> {
    let (dom, cuts) = (corpus.spans.len(), &corpus.cuts);
    let step = if dom > 256 && cuts.len() > 3 { 2 } else { 1 };
    let (n, wm_u8) = ((cuts.len() - 1).div_ceil(step), watermark.min(255) as u8);
    let use_cm = dom > 256 && wm_u8 >= 2 && slots.len() >= 500_000;
    let cm: Vec<AtomicU8> = (0..if use_cm { CM_LEN } else { 0 })
        .map(|_| AtomicU8::new(0))
        .collect();
    if use_cm {
        (0..n).into_par_iter().for_each(|si| {
            let (lo, hi) = (cuts[si * step], cuts[((si + 1) * step).min(cuts.len() - 1)]);
            let _ = corpus.scan_live(&slots[lo..hi], lo, |l, r, _, wt| {
                let (h1, h2) = cm_buckets(pack_pair(l, r));
                let add = wt.min(255) as u8;
                bump_u8(&cm[h1], add, wm_u8);
                if h2 != h1 {
                    bump_u8(&cm[h2], add, wm_u8);
                }
                Ok(())
            });
        });
    }
    let min_emit = if n == 1 { watermark } else { 1 };
    pool[..n]
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(si, col)| -> Result<()> {
            let (lo, hi) = (cuts[si * step], cuts[((si + 1) * step).min(cuts.len() - 1)]);
            let mut entries = Vec::<(u64, u64, PositionsBuilder)>::with_capacity(4096);
            let mut dense = vec![u32::MAX; if dom <= 256 { dom * dom } else { 0 }];
            let mut sparse =
                AHashMap::<u64, u32>::with_capacity(if dom <= 256 { 0 } else { 16384 });
            corpus.scan_live(&slots[lo..hi], lo, |l, r, pos, wt| {
                let key = pack_pair(l, r);
                if use_cm {
                    let (h1, h2) = cm_buckets(key);
                    if cm[h1].load(Ordering::Relaxed) < wm_u8
                        || cm[h2].load(Ordering::Relaxed) < wm_u8
                    {
                        return Ok(());
                    }
                }
                let ei = if dom <= 256 {
                    let cell = &mut dense[l as usize * dom + r as usize];
                    if *cell == u32::MAX {
                        *cell = entries.len() as u32;
                        entries.push((key, 0, PositionsBuilder::default()));
                    }
                    *cell as usize
                } else {
                    *sparse.entry(key).or_insert_with(|| {
                        entries.push((key, 0, PositionsBuilder::default()));
                        (entries.len() - 1) as u32
                    }) as usize
                };
                entries[ei].1 = entries[ei]
                    .1
                    .checked_add(wt)
                    .ok_or("BPE pair count exceeds u64")?;
                entries[ei].2.push(pos);
                Ok(())
            })?;
            for (key, count, mut pb) in entries {
                if count >= min_emit {
                    col.emit(
                        key,
                        i64::try_from(count).map_err(|_| "BPE pair count exceeds u64")?,
                        pb.finish(),
                    );
                }
            }
            Ok(())
        })?;
    Ok(n)
}

struct MergeCtx<'a> {
    spans: &'a [u32],
    weights: &'a WeightRuns,
    max_len: usize,
    min_born: u64,
    min_new_id: u32,
    shards: &'a [Shard],
}

fn run_stripes<T: Slot>(
    buf: &mut [T],
    occ_buf: &mut [u32],
    cuts: &[usize],
    ctx: &MergeCtx<'_>,
    rules: &[(Pair, u32, Positions)],
    pool: &mut [StripeCollector],
    parallel: bool,
) -> usize {
    let step = |s: &mut [T], occ: &mut [u32], base: usize, col: &mut StripeCollector| {
        col.slots
            .iter_mut()
            .for_each(|v| v.resize(ctx.spans.len(), u32::MAX));
        let (lo, hi) = (base as u32, (base + s.len()) as u32);
        for &(pair, id, ref pos) in rules {
            if occ.is_empty() {
                merge_stripe::<T, false>(
                    s,
                    occ,
                    base,
                    ctx,
                    (pair, id),
                    pos.iter_range(lo, hi),
                    col,
                );
            } else {
                merge_stripe::<T, true>(s, occ, base, ctx, (pair, id), pos.iter_range(lo, hi), col);
            }
        }
    };
    if !parallel {
        step(buf, occ_buf, 0, &mut pool[0]);
        return 1;
    }
    let has_occ = !occ_buf.is_empty();
    let (mut slices, mut rest, mut o_rest) = (Vec::with_capacity(cuts.len() - 1), buf, occ_buf);
    for w in cuts.windows(2) {
        let len = w[1] - w[0];
        let (h, t) = rest.split_at_mut(len);
        let (oh, ot) = o_rest.split_at_mut(if has_occ { len } else { 0 });
        slices.push((w[0], h, oh));
        (rest, o_rest) = (t, ot);
    }
    let n = slices.len();
    slices
        .into_par_iter()
        .zip(&mut pool[..n])
        .for_each(|((base, s, occ), col)| step(s, occ, base, col));
    n
}

#[derive(Default)]
pub(super) struct StripeCollector {
    slots: [Vec<u32>; 2],
    groups: Vec<(u32, u64, u64, PositionsBuilder)>,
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
        let slot = &mut self.slots[side][nbr as usize];
        if *slot == u32::MAX {
            *slot = self.groups.len() as u32;
            self.groups.push((
                (nbr << 1) | (side as u32),
                0,
                0,
                PositionsBuilder::default(),
            ));
        }
        let g = &mut self.groups[*slot as usize];
        g.1 += w;
        if let Some(p) = born_pos {
            g.2 += w;
            g.3.push(p);
        }
    }

    fn flush_rule(&mut self, (a, b): Pair, id: u32, ctx: &MergeCtx<'_>) {
        let Self {
            slots,
            groups,
            mask,
            by_shard,
        } = self;
        let mut emit = |k: u64, d: i64, p: Positions| {
            let s = shard_of(k);
            *mask |= 1 << s;
            by_shard[s].push((k, d, p));
        };
        for (tag, rem_w, born_w, mut pos) in groups.drain(..) {
            let (side, nbr) = ((tag & 1) as usize, tag >> 1);
            slots[side][nbr as usize] = u32::MAX;
            if rem_w != 0 {
                let (x, y) = if side == 0 { (nbr, a) } else { (b, nbr) };
                let k = pack_pair(x, y);
                if x == id || y == id || x >= ctx.min_new_id || y >= ctx.min_new_id {
                    emit(k, -(rem_w as i64), Positions::default());
                } else if let Some((cnt, _)) = ctx.shards[shard_of(k)].pairs.get(&k) {
                    cnt.fetch_sub(rem_w, Ordering::Relaxed);
                }
            }
            if !pos.is_empty() && born_w >= ctx.min_born {
                let (u, v) = if side == 0 { (nbr, id) } else { (id, nbr) };
                emit(pack_pair(u, v), born_w as i64, pos.finish());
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

fn merge_stripe<T: Slot, const OCC: bool>(
    tok: &mut [T],
    occ: &mut [u32],
    base: usize,
    ctx: &MergeCtx<'_>,
    ((a, b), id): (Pair, u32),
    mut iter: impl Iterator<Item = u32>,
    col: &mut StripeCollector,
) {
    let (a_s, b_s, id_s) = (T::from_u32(a), T::from_u32(b), T::from_u32(id));
    let (sa0, sb0) = (
        ctx.spans[a as usize] as usize,
        ctx.spans[b as usize] as usize,
    );
    let (bound, mut min_pos, mut run_end, mut wt) = ((base + tok.len()) as u32, 0usize, 0u32, 1u64);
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
        let sa = if OCC {
            let v = occ[p];
            if v == 0 || (v & RIGHT_TAG) != 0 {
                continue;
            }
            v as usize
        } else {
            sa0
        };
        let q = p + sa;
        if tok.get(q) != Some(&b_s) {
            continue;
        }
        let sb = if OCC {
            let v = occ[q];
            if v == 0 || (v & RIGHT_TAG) != 0 {
                continue;
            }
            v as usize
        } else {
            sb0
        };
        let (sid, after) = (sa + sb, q + sb);
        min_pos = after;
        if gp >= run_end {
            (wt, run_end) = ctx.weights.run_at(gp, bound);
        }
        let l = tok[p - 1].to_u32();
        if l != SEP {
            let ls = if OCC {
                occ[p - 1] & !RIGHT_TAG
            } else {
                ctx.spans[l as usize]
            };
            if ls as usize + sa <= 2 || ls as usize + sa < ctx.max_len {
                col.record(
                    0,
                    l,
                    wt,
                    (ls as usize + sid < ctx.max_len).then_some(gp - ls),
                );
            }
        }
        let r = tok.get(after).map_or(SEP, |x| x.to_u32());
        if r != SEP {
            let rs = if OCC {
                (occ[after] & !RIGHT_TAG) as usize
            } else {
                ctx.spans[r as usize] as usize
            };
            if sb + rs <= 2 || sb + rs < ctx.max_len {
                col.record(1, r, wt, (sid + rs < ctx.max_len).then_some(gp));
            }
        }
        tok[p] = id_s;
        if q + 1 != after {
            tok[q] = T::SEP;
        }
        tok[after - 1] = id_s;
        if OCC {
            occ[q] = 0;
            occ[p] = sid as u32;
            occ[after - 1] = (sid as u32) | RIGHT_TAG;
        }
    }
    col.flush_rule((a, b), id, ctx);
}

impl Shard {
    fn commit(&mut self, watermark: u64) -> Result<Vec<(u64, u64)>> {
        let n = self.inbox.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 && !self.pairs.contains_key(&self.inbox[0].0) {
            let (k, d, p) = self.inbox.pop().unwrap();
            if i128::from(d) >= i128::from(watermark) && p.len() > 0 {
                let t = d as u64;
                self.pairs.insert(k, (AtomicU64::new(t), p));
                return Ok(vec![(k, t)]);
            }
            return Ok(Vec::new());
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&i| self.inbox[i as usize].0);
        let (mut out, mut parts, mut i) = (Vec::new(), Vec::new(), 0);
        while i < n {
            let key = self.inbox[order[i] as usize].0;
            let mut signed = 0i128;
            while i < n && self.inbox[order[i] as usize].0 == key {
                let d = &mut self.inbox[order[i] as usize];
                signed += i128::from(d.1);
                let p = std::mem::take(&mut d.2);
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
