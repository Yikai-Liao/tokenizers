//! Exact `Word::merge` fallback for the rare case where a merge reuses an active ID.

use super::word::{WithFirstLastIterator, Word};
use super::{BpeTrainer, intern_token};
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
    let (mut w2id, mut id2w) = trainer.init_vocab_sequential(entries);
    let (mut words, mut buf) = (Vec::with_capacity(entries.len()), String::new());
    for (text, count) in entries {
        let mut word = Word::new();
        for (first, last, c) in text.as_ref().chars().with_first_and_last() {
            if let Some(id) =
                trainer.intern_initial_char(c, first, last, &mut buf, &mut w2id, &mut id2w)?
            {
                word.add(id, 1);
            }
        }
        words.push((word, *count));
    }

    let (mut counts, mut dirty) = (
        AHashMap::<Pair, i64>::new(),
        AHashMap::<Pair, Vec<usize>>::new(),
    );
    let push_dirty = |dirty: &mut AHashMap<Pair, Vec<usize>>, p: Pair, wi: usize| {
        let list = dirty.entry(p).or_default();
        if list.last() != Some(&wi) {
            list.push(wi);
        }
    };
    for (wi, (word, w)) in words.iter().enumerate() {
        for win in word.get_chars().windows(2) {
            let p = (win[0], win[1]);
            *counts.entry(p).or_default() += *w as i64;
            push_dirty(&mut dirty, p, wi);
        }
    }

    let (mut cohorts, mut queue) = (Vec::new(), BinaryHeap::new());
    let (max_len, mut merges) = (trainer.max_token_length.unwrap_or(usize::MAX), Vec::new());
    while w2id.len() < trainer.vocab_size {
        for (p, list) in dirty.drain() {
            let c = counts[&p];
            if c > 0 {
                cohorts.push(list);
                queue.push((c as u64, Reverse(p), Reverse(cohorts.len() as u32 - 1)));
            }
        }
        let Some((cached, rp, rc)) = queue.pop() else {
            break;
        };
        let cur = counts[&rp.0] as u64;
        if cached != cur {
            queue.push((cur, rp, rc));
            continue;
        }
        if cur < 1 || cur < trainer.min_frequency {
            break;
        }
        let tok = trainer.format_merge_token(rp.0, &id2w);
        let (id, _) = intern_token(&tok, &mut w2id, &mut id2w)?;
        merges.push((rp.0, id));
        for wi in std::mem::take(&mut cohorts[rc.0 as usize]) {
            let (word, w) = &mut words[wi];
            for (p, d) in word.merge(rp.0.0, rp.0.1, id, max_len) {
                *counts.entry(p).or_default() += i64::from(d) * (*w as i64);
                if d > 0 {
                    push_dirty(&mut dirty, p, wi);
                }
            }
        }
    }
    Ok(trainer.finish_parts(w2id, id2w, merges))
}
