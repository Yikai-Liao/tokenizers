//! Exact `Word::merge` fallback for the rare case where a merge reuses an active ID.

use super::BpeTrainer;
use super::word::{WithFirstLastIterator, Word};
use ahash::AHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use tk_encode::Result;
use tk_encode::models::bpe::{Merges, Pair, Vocab};
use tk_encode::vocab::bucket_added_vocabulary::AddedToken;

pub(super) fn train_reuse<S: AsRef<str> + Sync>(
    trainer: &BpeTrainer,
    entries: &[(S, u64)],
) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
    let (mut w2id, mut id2w) = trainer.init_vocab(entries);
    let (mut words, mut buf) = (Vec::with_capacity(entries.len()), String::new());
    for (text, count) in entries {
        let mut word = Word::new();
        for (first, last, c) in text.as_ref().chars().with_first_and_last() {
            if let Some(id) = trainer.intern_initial_char(c, first, last, &mut buf, &mut w2id, &mut id2w)? {
                word.add(id, 1);
            }
        }
        words.push((word, *count));
    }

    let (mut counts, mut dirty) = (AHashMap::<Pair, i64>::new(), AHashMap::<Pair, Vec<usize>>::new());
    for (wi, (word, w)) in words.iter().enumerate() {
        for win in word.get_chars().windows(2) {
            let p = (win[0], win[1]);
            *counts.entry(p).or_default() += *w as i64;
            let list = dirty.entry(p).or_default();
            if list.last() != Some(&wi) {
                list.push(wi);
            }
        }
    }

    let (mut cohorts, mut queue) = (Vec::with_capacity(dirty.len()), BinaryHeap::with_capacity(dirty.len()));
    let enqueue_dirty = |dirty: &mut AHashMap<Pair, Vec<usize>>, counts: &AHashMap<Pair, i64>, cohorts: &mut Vec<Vec<usize>>, queue: &mut BinaryHeap<_>| {
        for (p, list) in dirty.drain() {
            if counts[&p] > 0 {
                let cid = cohorts.len() as u32;
                cohorts.push(list);
                queue.push((counts[&p] as u64, Reverse(p), Reverse(cid)));
            }
        }
    };
    enqueue_dirty(&mut dirty, &counts, &mut cohorts, &mut queue);

    let (max_len, mut merges) = (trainer.max_token_length.unwrap_or(usize::MAX), Vec::new());
    while w2id.len() < trainer.vocab_size {
        let Some((cached, rev_pair, rev_cid)) = queue.pop() else { break };
        let cur = counts[&rev_pair.0] as u64;
        if cached != cur {
            queue.push((cur, rev_pair, rev_cid));
            continue;
        }
        if cur < 1 || cur < trainer.min_frequency {
            break;
        }
        let (id, _) = trainer.intern_merge(rev_pair.0, &mut w2id, &mut id2w)?;
        merges.push((rev_pair.0, id));
        for wi in std::mem::take(&mut cohorts[rev_cid.0 as usize]) {
            let (word, w) = &mut words[wi];
            for (p, d) in word.merge(rev_pair.0.0, rev_pair.0.1, id, max_len) {
                *counts.entry(p).or_default() += i64::from(d) * (*w as i64);
                if d > 0 {
                    let list = dirty.entry(p).or_default();
                    if list.last() != Some(&wi) {
                        list.push(wi);
                    }
                }
            }
        }
        enqueue_dirty(&mut dirty, &counts, &mut cohorts, &mut queue);
    }
    Ok(trainer.finish_parts(w2id, id2w, merges))
}
