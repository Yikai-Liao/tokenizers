//! Parallel BPE feed aggregation into flat unique `(word, count)` entries.

use ahash::{AHashMap, RandomState};
use compact_str::CompactString;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::hash_map::Entry;
use std::fmt;
use std::sync::Mutex;
use tk_encode::Result;

type CountMap = AHashMap<CompactString, u64>;

const SHARDS: usize = 64;
const LOCAL_LIMIT: usize = 2048;
const BATCH_SIZE: usize = 32;

#[derive(Clone, Default)]
pub(super) struct WordCounts(pub(super) Vec<(CompactString, u64)>);

impl fmt::Debug for WordCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.0.iter().map(|(w, c)| (w, c)))
            .finish()
    }
}

impl PartialEq for WordCounts {
    fn eq(&self, other: &Self) -> bool {
        if self.0.len() != other.0.len() {
            return false;
        }
        if self.0 == other.0 {
            return true;
        }
        let m: AHashMap<&str, u64> = other.0.iter().map(|(w, c)| (w.as_str(), *c)).collect();
        self.0.iter().all(|(w, c)| m.get(w.as_str()) == Some(c))
    }
}

impl Eq for WordCounts {}

impl Serialize for WordCounts {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().map(|(w, c)| (w, c)))
    }
}

impl<'de> Deserialize<'de> for WordCounts {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        CountMap::deserialize(d).map(|m| Self(m.into_iter().collect()))
    }
}

pub(super) fn count<I, S, F>(iterator: I, process: &F) -> Result<WordCounts>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
    F: Fn(&str) -> Result<Vec<String>> + Sync,
{
    let workers = rayon::current_num_threads();
    if workers <= 1 {
        let mut counts = CountMap::new();
        for seq in iterator {
            for word in process(seq.as_ref())? {
                add_word(&mut counts, word);
            }
        }
        return Ok(WordCounts(counts.into_iter().collect()));
    }

    let hasher = RandomState::new();
    let shards: [Mutex<CountMap>; SHARDS] =
        std::array::from_fn(|_| Mutex::new(CountMap::with_hasher(hasher.clone())));
    let flush = |local: &mut CountMap, out: &mut [Vec<(CompactString, u64)>; SHARDS]| {
        for (w, c) in local.drain() {
            out[(hasher.hash_one(w.as_str()) as usize) & (SHARDS - 1)].push((w, c));
        }
        for (shard, bucket) in shards.iter().zip(out.iter_mut()) {
            if !bucket.is_empty() {
                let mut map = shard.lock().unwrap();
                for (w, c) in bucket.drain(..) {
                    *map.entry(w).or_default() += c;
                }
            }
        }
    };

    let mut iter = iterator.fuse();
    let mut singles = workers;
    let batches = std::iter::from_fn(move || {
        let take = if singles > 0 { 1 } else { BATCH_SIZE };
        singles = singles.saturating_sub(1);
        let b: Vec<_> = iter.by_ref().take(take).collect();
        (!b.is_empty()).then_some(b)
    });

    batches
        .par_bridge()
        .try_fold(
            || {
                (
                    CountMap::with_capacity_and_hasher(LOCAL_LIMIT, hasher.clone()),
                    std::array::from_fn(|_| Vec::new()),
                )
            },
            |(mut local, mut out), batch| -> Result<_> {
                for seq in batch {
                    for word in process(seq.as_ref())? {
                        if add_word(&mut local, word) && local.len() >= LOCAL_LIMIT {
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
    let mut entries = Vec::with_capacity(maps.iter().map(|m| m.len()).sum());
    for m in maps {
        entries.extend(m);
    }
    Ok(WordCounts(entries))
}

#[inline]
fn add_word(counts: &mut CountMap, word: String) -> bool {
    match counts.entry(CompactString::from(word)) {
        Entry::Occupied(mut e) => {
            *e.get_mut() += 1;
            false
        }
        Entry::Vacant(e) => {
            e.insert(1);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{BpeTrainer, Trainer};

    #[test]
    fn parallel_feed_and_entries_match_serial_and_preserve_errors() {
        let lines: Vec<String> = (0..5000)
            .map(|i| format!("tok_{} word_{} common repeat_{}", i % 97, i % 2053, i % 7))
            .collect();
        let split = |s: &str| Ok(s.split_whitespace().map(str::to_owned).collect());
        let run = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| {
                    let mut t = BpeTrainer::new(2, 128);
                    t.show_progress = false;
                    t.feed(lines.iter(), split).unwrap();
                    t
                })
        };
        let (serial, mut parallel) = (run(1), run(4));
        assert_eq!(serial, parallel);
        let before = parallel.clone();
        assert!(
            parallel
                .feed(["ok", "err"].iter(), |s| {
                    if s == "err" {
                        Err("boom".into())
                    } else {
                        Ok(vec![s.to_owned()])
                    }
                })
                .is_err()
        );
        assert_eq!(parallel, before);
        assert_eq!(
            serial.train_vocab().unwrap().1,
            parallel
                .do_train_entries(parallel.words.0.clone())
                .unwrap()
                .1
        );
    }
}
