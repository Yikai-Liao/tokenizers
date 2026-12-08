#![allow(clippy::map_entry)]

mod engine;
#[cfg(feature = "parity-aware-bpe")]
pub mod parity_trainer;
#[cfg(feature = "parity-aware-bpe")]
mod word;
#[cfg(feature = "parity-aware-bpe")]
pub use parity_trainer::{ParityBpeTrainer, ParityBpeTrainerBuilder, ParityVariant};
#[cfg(feature = "parity-aware-bpe")]
use word::{WithFirstLastIterator, Word};

use crate::Trainer;
use crate::progress::{ProgressBar, ProgressFormat, ProgressStyle};
use ahash::{AHashMap, AHashSet};
use compact_str::CompactString;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use tk_encode::Result;
use tk_encode::models::bpe::{BPE, BpeConfig, Merges, Pair, Vocab};
use tk_encode::vocab::bucket_added_vocabulary::AddedToken;

/// Builder for [`BpeTrainer`].
#[derive(Debug, Clone)]
pub struct BpeTrainerBuilder(BpeTrainer);

impl Default for BpeTrainerBuilder {
    fn default() -> Self {
        Self(BpeTrainer {
            min_frequency: 0,
            vocab_size: 30000,
            show_progress: true,
            progress_format: ProgressFormat::default(),
            special_tokens: Vec::new(),
            limit_alphabet: None,
            initial_alphabet: AHashSet::new(),
            continuing_subword_prefix: None,
            end_of_word_suffix: None,
            max_token_length: None,
            words: AHashMap::new(),
        })
    }
}

macro_rules! builder_methods {
    ($($name:ident : $ty:ty => $field:ident = $val:expr),* $(,)?) => {
        $(#[must_use] pub fn $name(mut self, v: $ty) -> Self { self.0.$field = $val(v); self })*
    };
}

impl BpeTrainerBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    builder_methods! {
        min_frequency: u64 => min_frequency = std::convert::identity,
        vocab_size: usize => vocab_size = std::convert::identity,
        show_progress: bool => show_progress = std::convert::identity,
        progress_format: ProgressFormat => progress_format = std::convert::identity,
        special_tokens: Vec<AddedToken> => special_tokens = std::convert::identity,
        limit_alphabet: usize => limit_alphabet = Some,
        initial_alphabet: HashSet<char> => initial_alphabet = |v: HashSet<char>| v.into_iter().collect(),
        continuing_subword_prefix: String => continuing_subword_prefix = Some,
        end_of_word_suffix: String => end_of_word_suffix = Some,
        max_token_length: Option<usize> => max_token_length = std::convert::identity,
    }
    pub fn build(self) -> BpeTrainer {
        self.0
    }
}

/// Trains a [`BPE`] model from word counts or token sequences.
///
/// ```
/// use tk_encode::models::bpe::{BPE, BpeConfig};
/// use tk_train::{BpeTrainer, Trainer};
///
/// let mut trainer = BpeTrainer::default();
/// trainer.show_progress = false;
/// trainer.feed(["Hello", "World"].iter(), |s| Ok(vec![s.to_owned()])).unwrap();
/// let (vocab, merges, _) = trainer.train_vocab().unwrap();
/// let mut config = BpeConfig::default();
/// config.vocab = vocab;
/// config.merges = merges;
/// let _model = BPE::from_config(config).unwrap();
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq)]
pub struct BpeTrainer {
    pub min_frequency: u64,
    pub vocab_size: usize,
    pub show_progress: bool,
    #[serde(skip)]
    pub progress_format: ProgressFormat,
    #[serde(with = "crate::added_token_serde")]
    pub special_tokens: Vec<AddedToken>,
    pub limit_alphabet: Option<usize>,
    pub initial_alphabet: AHashSet<char>,
    pub continuing_subword_prefix: Option<String>,
    pub end_of_word_suffix: Option<String>,
    pub max_token_length: Option<usize>,
    words: AHashMap<CompactString, u64>,
}

impl Default for BpeTrainer {
    fn default() -> Self {
        Self::builder().build()
    }
}

pub(super) fn intern_token(
    s: &str,
    w2id: &mut AHashMap<CompactString, u32>,
    id2w: &mut Vec<CompactString>,
) -> Result<(u32, bool)> {
    if let Some(&id) = w2id.get(s) {
        return Ok((id, true));
    }
    let id = u32::try_from(id2w.len())
        .ok()
        .filter(|&x| x < engine::SEP)
        .ok_or("BPE vocabulary exceeds 2^30")?;
    let cs = CompactString::from(s);
    id2w.push(cs.clone());
    w2id.insert(cs, id);
    Ok((id, false))
}

impl BpeTrainer {
    pub fn new(min_frequency: u64, vocab_size: usize) -> Self {
        Self {
            min_frequency,
            vocab_size,
            ..Default::default()
        }
    }

    pub fn builder() -> BpeTrainerBuilder {
        BpeTrainerBuilder::new()
    }

    fn setup_progress(&self) -> Option<ProgressBar> {
        if !self.show_progress || self.progress_format != ProgressFormat::Indicatif {
            return None;
        }
        let p = ProgressBar::new(0);
        p.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] {msg:<30!} {wide_bar} {pos:<9!}/{len:>9!}")
                .expect("Invalid progress template"),
        );
        Some(p)
    }

    fn emit_json_progress(&self, stage: &str, current: usize, total: usize) {
        if self.progress_format == ProgressFormat::JsonLines {
            eprintln!(r#"{{"stage":"{stage}","current":{current},"total":{total}}}"#);
        }
    }

    pub(super) fn finalize_progress(&self, p: &Option<ProgressBar>, final_len: usize, stage: &str) {
        if let Some(p) = p {
            p.set_length(final_len as u64);
            p.finish();
            println!();
        }
        self.emit_json_progress(stage, final_len, final_len);
    }

    pub(super) fn update_progress(
        &self,
        p: &Option<ProgressBar>,
        len: usize,
        message: &'static str,
    ) {
        if let Some(p) = p {
            p.set_message(message);
            p.set_length(len as u64);
            p.reset();
        }
        self.emit_json_progress(message, 0, len);
    }

    #[inline]
    pub(super) fn format_merge_token(&self, pair: Pair, id2w: &[CompactString]) -> CompactString {
        let part_a = id2w[pair.0 as usize].as_str();
        let mut part_b = id2w[pair.1 as usize].as_str();
        if let Some(prefix) = &self.continuing_subword_prefix
            && let Some(rest) = part_b.strip_prefix(prefix)
        {
            part_b = rest;
        }
        let mut out = CompactString::with_capacity(part_a.len() + part_b.len());
        out.push_str(part_a);
        out.push_str(part_b);
        out
    }

    pub(super) fn finish_parts(
        &self,
        w2id: AHashMap<CompactString, u32>,
        id2w: Vec<CompactString>,
        merges: Vec<(Pair, u32)>,
    ) -> (Vocab, Merges, Vec<AddedToken>) {
        let s = |id: u32| id2w[id as usize].to_string();
        let vocab: Vocab = w2id.into_iter().map(|(_, v)| (s(v), v)).collect();
        let merges: Merges = merges.into_iter().map(|(p, _)| (s(p.0), s(p.1))).collect();
        (vocab, merges, self.special_tokens.clone())
    }

    pub fn train_vocab(&self) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        self.do_train(&self.words)
    }

    pub fn do_train(
        &self,
        word_counts: &AHashMap<CompactString, u64>,
    ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let entries: Vec<(&str, u64)> = word_counts.iter().map(|(w, &c)| (w.as_str(), c)).collect();
        self.train_slice(&entries, None)
    }

    fn train_slice<S: AsRef<str> + Sync>(
        &self,
        entries: &[(S, u64)],
        init_wm: Option<u64>,
    ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let progress = self.setup_progress();
        let (mut w2id, mut id2w, mut corpus) = engine::Corpus::build(self, entries, &progress)?;

        self.update_progress(&progress, entries.len(), "Count pairs");
        let mut index = engine::PairIndex::build(&corpus, self.min_frequency, init_wm)?;
        self.finalize_progress(&progress, entries.len(), "Count pairs");

        self.update_progress(&progress, self.vocab_size, "Compute merges");
        let (mut merges, mut batch, mut seen_reuse) = (
            Vec::new(),
            Vec::<(Pair, u32, engine::Positions)>::new(),
            AHashSet::<Pair>::new(),
        );
        let (mut seen_l, mut seen_r, mut gen_id) = (Vec::new(), Vec::new(), 0u32);
        while w2id.len() < self.vocab_size {
            batch.clear();
            gen_id = gen_id.wrapping_add(1);
            if gen_id == 0 {
                seen_l.fill(0);
                seen_r.fill(0);
                gen_id = 1;
            }
            seen_l.resize(id2w.len(), 0);
            seen_r.resize(id2w.len(), 0);
            let mut lowered = false;
            while w2id.len() < self.vocab_size {
                let Some((pair, _)) = index.peek_certified() else {
                    break;
                };
                if !batch.is_empty()
                    && (pair.0 == pair.1
                        || seen_r[pair.0 as usize] == gen_id
                        || seen_l[pair.1 as usize] == gen_id)
                {
                    break;
                }
                let tok = self.format_merge_token(pair, &id2w);
                let pre_existed = w2id.contains_key(tok.as_str());
                if !batch.is_empty() && pre_existed {
                    break;
                }
                if pre_existed && index.lower_to_one(&corpus)? {
                    lowered = true;
                    break;
                }
                let (id, existed) = intern_token(&tok, &mut w2id, &mut id2w)?;
                let (_, pos) = index.pop_certified();
                seen_l[pair.0 as usize] = gen_id;
                seen_r[pair.1 as usize] = gen_id;
                if existed && seen_reuse.is_empty() {
                    seen_reuse.extend(merges.iter().map(|&(p, _)| p));
                }
                if seen_reuse.is_empty() || seen_reuse.insert(pair) {
                    merges.push((pair, id));
                }
                batch.push((pair, id, pos));
                if pair.0 == pair.1 || existed {
                    break;
                }
            }
            if lowered {
                continue;
            }
            if batch.is_empty() {
                if index.advance_watermark(&corpus)? {
                    continue;
                }
                break;
            }
            index.apply_rules(&mut corpus, id2w.len(), &batch)?;
            if let Some(p) = &progress {
                p.inc(batch.len() as u64);
            }
            self.emit_json_progress("Compute merges", merges.len(), self.vocab_size);
        }
        index.retire();
        self.finalize_progress(&progress, merges.len(), "Compute merges");
        Ok(self.finish_parts(w2id, id2w, merges))
    }
}

impl Trainer for BpeTrainer {
    type Model = BPE;

    fn train(&self, model: &mut BPE) -> Result<Vec<AddedToken>> {
        let (vocab, merges, special_tokens) = self.train_vocab()?;
        let mut config = BpeConfig::default();
        config.vocab = vocab;
        config.merges = merges;
        config.continuing_subword_prefix = self.continuing_subword_prefix.clone();
        config.end_of_word_suffix = self.end_of_word_suffix.clone();
        *model = BPE::from_config(config)?;
        Ok(special_tokens)
    }

    fn should_show_progress(&self) -> bool {
        self.show_progress
    }

    fn feed<I, S, F>(&mut self, iterator: I, process: F) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> Result<Vec<String>> + Sync,
    {
        self.words = engine::count_feed(iterator, &process)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Reverse;
    use std::time::Instant;

    #[test]
    fn test_train() {
        let word_counts: AHashMap<CompactString, u64> = [
            ("roses".into(), 1),
            ("are".into(), 2),
            ("red".into(), 1),
            ("voilets".into(), 1),
            ("blue".into(), 1),
            ("BERT".into(), 1),
            ("is".into(), 2),
            ("big".into(), 1),
            ("and".into(), 1),
            ("so".into(), 1),
            ("GPT-2".into(), 1),
        ]
        .iter()
        .cloned()
        .collect();
        let trainer = BpeTrainer::builder()
            .show_progress(false)
            .min_frequency(2)
            .build();
        let (trained_vocab, merges, _) = trainer.do_train(&word_counts).unwrap();
        let expected_vocab: AHashMap<String, u32> = [
            ("-".into(), 0),
            ("2".into(), 1),
            ("B".into(), 2),
            ("E".into(), 3),
            ("G".into(), 4),
            ("P".into(), 5),
            ("R".into(), 6),
            ("T".into(), 7),
            ("a".into(), 8),
            ("b".into(), 9),
            ("d".into(), 10),
            ("e".into(), 11),
            ("g".into(), 12),
            ("i".into(), 13),
            ("l".into(), 14),
            ("n".into(), 15),
            ("o".into(), 16),
            ("r".into(), 17),
            ("s".into(), 18),
            ("t".into(), 19),
            ("u".into(), 20),
            ("v".into(), 21),
            ("re".into(), 22),
            ("are".into(), 23),
            ("is".into(), 24),
        ]
        .into_iter()
        .collect();
        assert_eq!(trained_vocab, expected_vocab);
        let expected_merges: Merges = vec![
            ("r".into(), "e".into()),
            ("a".into(), "re".into()),
            ("i".into(), "s".into()),
        ];
        assert_eq!(merges, expected_merges);
    }

    #[test]
    fn bpe_test_max_token_length_16() {
        let max_token_length = 16;
        let long_word_counts: AHashMap<CompactString, u64> = [
            ("singlelongtokenwithoutcasechange", 2),
            ("singleLongTokenWithCamelCaseChange", 2),
            ("Longsingletokenwithpunctu@t!onwithin", 2),
            ("Anotherlongsingletokenwithnumberw1th1n", 2),
            ("짧은한글문자열짧은한", 2),
            ("긴한글문자열긴한글문자열긴한글문", 2),
            ("短字符串短字符串短字", 2),
            ("长字符串长字符串长字符串长字符串", 2),
            ("短い文字列短い文字列", 2),
            ("長い文字列長い文字列長い文字列長", 2),
            ("so", 2),
            ("GPT-2", 2),
        ]
        .iter()
        .map(|(k, v)| (CompactString::from(*k), *v))
        .collect();
        let trainer = BpeTrainer::builder()
            .max_token_length(Some(max_token_length))
            .show_progress(false)
            .min_frequency(0)
            .build();
        let (vocab, _, _) = trainer.do_train(&long_word_counts).unwrap();
        for token in vocab.keys() {
            assert!(token.chars().count() <= max_token_length);
        }
    }

    #[test]
    fn bpe_test_max_token_length_direct_assert() {
        let long_word_counts: AHashMap<CompactString, u64> = [
            ("sin", 2),
            ("Sin", 2),
            ("Lon", 2),
            ("Ano", 2),
            ("짧은한", 2),
            ("긴한글", 2),
            ("短字符", 2),
            ("长字符", 2),
            ("短い文", 2),
            ("長い文", 2),
            ("so", 2),
            ("GP", 2),
        ]
        .iter()
        .map(|(k, v)| (CompactString::from(*k), *v))
        .collect();
        let trainer = BpeTrainer::builder()
            .max_token_length(Some(2))
            .show_progress(false)
            .min_frequency(0)
            .build();
        let (trained_vocab, _, _) = trainer.do_train(&long_word_counts).unwrap();
        let expected_vocab: AHashMap<String, u32> = [
            ("短", 12),
            ("n", 6),
            ("i", 5),
            ("s", 8),
            ("字符", 23),
            ("長", 14),
            ("긴", 17),
            ("い文", 22),
            ("L", 2),
            ("in", 21),
            ("o", 7),
            ("은한", 29),
            ("S", 4),
            ("P", 3),
            ("so", 27),
            ("符", 13),
            ("文", 11),
            ("字", 10),
            ("짧", 19),
            ("GP", 25),
            ("글", 16),
            ("G", 1),
            ("An", 24),
            ("长", 15),
            ("A", 0),
            ("Lo", 26),
            ("긴한", 28),
            ("い", 9),
            ("한", 20),
            ("은", 18),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(trained_vocab, expected_vocab);
    }

    #[test]
    fn parallel_feed_matches_serial_and_preserves_state_on_error() {
        let lines: Vec<String> = (0..40_000)
            .map(|i| format!("tok_{} word_{i} common repeat_{}", i % 97, i % 7))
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
            serial.train_vocab().unwrap(),
            parallel.train_vocab().unwrap()
        );
    }

    // Textbook First-Principles Strict BPE Reference Oracle (Sennrich et al. 2016 all-occurrences)
    fn strict_bpe_oracle<S: AsRef<str>>(
        tr: &BpeTrainer,
        entries: &[(S, u64)],
    ) -> (Vocab, Merges, Vec<AddedToken>) {
        let pre = tr.continuing_subword_prefix.as_deref().unwrap_or("");
        let suf = tr.end_of_word_suffix.as_deref().unwrap_or("");
        let dec = [
            false,
            !pre.is_empty(),
            !suf.is_empty(),
            !pre.is_empty() || !suf.is_empty(),
        ];
        let (mut w2id, mut id2w) = (AHashMap::new(), Vec::new());
        for t in &tr.special_tokens {
            let _ = intern_token(&t.content, &mut w2id, &mut id2w).unwrap();
        }
        let mut cmap: AHashMap<char, (u8, u64)> = tr
            .initial_alphabet
            .iter()
            .map(|&c| (c, (0u8, u64::MAX)))
            .collect();
        for (word, wt) in entries {
            let s = word.as_ref();
            let end = s.len();
            for (bi, c) in s.char_indices() {
                let r = usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1);
                let e = cmap.entry(c).or_default();
                e.0 |= 1u8 << r;
                e.1 = e.1.saturating_add(*wt);
            }
        }
        let mut chars: Vec<(char, u8, u64)> =
            cmap.into_iter().map(|(c, (m, f))| (c, m, f)).collect();
        if let Some(lim) = tr.limit_alphabet
            && chars.len() > lim
        {
            chars.sort_unstable_by_key(|&(c, _, f)| (Reverse(f), c as u32));
            chars.truncate(lim);
        }
        chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
        let kept: AHashSet<char> = chars.iter().map(|&(c, _, _)| c).collect();
        let mut utf8 = [0u8; 4];
        for &(c, _, _) in &chars {
            let _ = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w).unwrap();
        }
        for (r, &is_dec) in dec.iter().enumerate().skip(1) {
            if !is_dec {
                continue;
            }
            let (p, s) = (
                if (r & 1) != 0 { pre } else { "" },
                if (r & 2) != 0 { suf } else { "" },
            );
            for &(c, mask, _) in &chars {
                if (mask & (1 << r)) != 0 {
                    let tok = format!("{p}{c}{s}");
                    let _ = intern_token(&tok, &mut w2id, &mut id2w).unwrap();
                }
            }
        }
        // Build word symbol sequences: each symbol is (token_id: u32, char_span: usize)
        let mut words: Vec<(Vec<(u32, usize)>, u64)> = Vec::new();
        for (word, wt) in entries {
            if *wt == 0 {
                continue;
            }
            let s = word.as_ref();
            let end = s.len();
            let mut syms = Vec::new();
            for (bi, c) in s.char_indices() {
                if !kept.contains(&c) {
                    continue;
                }
                let r = usize::from(bi > 0) | (usize::from(bi + c.len_utf8() == end) << 1);
                let tok = if dec[r] {
                    let p = if (r & 1) != 0 { pre } else { "" };
                    let sf = if (r & 2) != 0 { suf } else { "" };
                    format!("{p}{c}{sf}")
                } else {
                    c.to_string()
                };
                syms.push((w2id[tok.as_str()], 1));
            }
            if syms.len() >= 2 {
                words.push((syms, *wt));
            }
        }
        let max_len = tr.max_token_length.unwrap_or(usize::MAX);
        let floor = tr.min_frequency.max(1);
        let (mut merges, mut emitted) = (Vec::new(), AHashSet::new());
        while w2id.len() < tr.vocab_size {
            let mut counts: AHashMap<Pair, u64> = AHashMap::new();
            for (syms, wt) in &words {
                for w in syms.windows(2) {
                    let span_sum = w[0].1 + w[1].1;
                    if span_sum <= 2 || span_sum < max_len {
                        *counts.entry((w[0].0, w[1].0)).or_default() += *wt;
                    }
                }
            }
            let best = counts
                .into_iter()
                .filter(|&(_, c)| c >= floor)
                .max_by_key(|&(p, c)| (c, Reverse(p)));
            let Some((pair, _)) = best else {
                break;
            };
            let tok = tr.format_merge_token(pair, &id2w);
            let (id, _) = intern_token(&tok, &mut w2id, &mut id2w).unwrap();
            if emitted.insert(pair) {
                merges.push((pair, id));
            }
            for (syms, _) in &mut words {
                let mut next = Vec::with_capacity(syms.len());
                let mut i = 0;
                while i < syms.len() {
                    if i + 1 < syms.len()
                        && syms[i].0 == pair.0
                        && syms[i + 1].0 == pair.1
                        && (syms[i].1 + syms[i + 1].1 <= 2 || syms[i].1 + syms[i + 1].1 < max_len)
                    {
                        next.push((id, syms[i].1 + syms[i + 1].1));
                        i += 2;
                    } else {
                        next.push(syms[i]);
                        i += 1;
                    }
                }
                *syms = next;
            }
        }
        tr.finish_parts(w2id, id2w, merges)
    }

    #[test]
    fn test_strict_bpe_fuzz_500_and_permutation_invariance() {
        // 1. Permutation invariance under affixes + ties (upstream failed this!)
        let tr_perm = BpeTrainer::builder()
            .vocab_size(6)
            .min_frequency(1)
            .show_progress(false)
            .continuing_subword_prefix("##".into())
            .build();
        let r1 = tr_perm.train_slice(&[("ab", 5), ("ac", 5)], None).unwrap();
        let r2 = tr_perm.train_slice(&[("ac", 5), ("ab", 5)], None).unwrap();
        assert_eq!(r1, r2, "Strict BPE must be 100% permutation-invariant!");

        // 2. 500-seed adversarial fuzzing across ##, ###, </w>, self-overlapping 'a', limit_alphabet, max_token_length, watermarks, 1t vs 4t
        let prefixes = [None, Some("##"), Some("a")];
        let suffixes = [None, Some("</w>"), Some("a")];
        let alphabet = ['#', 'a', 'b', 'c', 'd', '猫', '🙂'];

        for seed in 0..500u64 {
            let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517cc1b727220a95;
            let mut next = || {
                st ^= st >> 12;
                st ^= st << 25;
                st ^= st >> 27;
                st.wrapping_mul(0x2545F4914F6CDD1D)
            };
            let mut map = AHashMap::<String, u64>::new();
            for _ in 0..48 {
                let len = (next() % 7 + 1) as usize;
                let w: String = (0..len)
                    .map(|_| alphabet[(next() as usize) % alphabet.len()])
                    .collect();
                *map.entry(w).or_default() += (next() % 12) + 1;
            }
            // Inject explicit "###" / "####" markdown stress words
            map.entry("###".into()).or_insert(9);
            map.entry("####".into()).or_insert(6);

            let entries: Vec<(CompactString, u64)> =
                map.into_iter().map(|(k, v)| (k.into(), v)).collect();
            let mut rev_entries = entries.clone();
            rev_entries.reverse();

            let mut b = BpeTrainer::builder()
                .show_progress(false)
                .vocab_size(42)
                .min_frequency((seed % 3) + 1);
            if let Some(p) = prefixes[(seed as usize) % prefixes.len()] {
                b = b.continuing_subword_prefix(p.into());
            }
            if let Some(s) = suffixes[((seed as usize) / 3) % suffixes.len()] {
                b = b.end_of_word_suffix(s.into());
            }
            if seed % 4 == 0 {
                b = b.limit_alphabet(5);
            }
            if seed % 5 == 0 {
                b = b.max_token_length(Some(((seed % 5) + 1) as usize));
            }
            if seed % 6 == 0 {
                b = b.special_tokens(vec![
                    AddedToken::from("ab", true),
                    AddedToken::from("###", true),
                    AddedToken::from("猫a", true),
                ]);
            }
            let trainer = b.build();
            let expected = strict_bpe_oracle(&trainer, &entries);
            let serial = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap()
                .install(|| trainer.train_slice(&entries, Some(8)).unwrap());
            let parallel = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap()
                .install(|| trainer.train_slice(&rev_entries, Some(16)).unwrap());

            assert_eq!(serial.0, expected.0, "1t vocab mismatch on seed {seed}");
            assert_eq!(serial.1, expected.1, "1t merges mismatch on seed {seed}");
            assert_eq!(
                parallel.0, expected.0,
                "4t reversed-input vocab mismatch on seed {seed}"
            );
            assert_eq!(
                parallel.1, expected.1,
                "4t reversed-input merges mismatch on seed {seed}"
            );

            // Verify tk-encode BPE::from_config accepts 100% of trained models cleanly!
            let mut cfg = BpeConfig::default();
            cfg.vocab = parallel.0;
            cfg.merges = parallel.1;
            cfg.continuing_subword_prefix = trainer.continuing_subword_prefix.clone();
            cfg.end_of_word_suffix = trainer.end_of_word_suffix.clone();
            BPE::from_config(cfg)
                .unwrap_or_else(|e| panic!("BPE::from_config failed on seed {seed}: {e}"));
        }

        // 3. Benchmark CODE_WITH_### under Strict First-Principles BPE!
        let mut stems_map: AHashMap<CompactString, u64> = AHashMap::new();
        let stems = [
            "function",
            "return",
            "const",
            "struct",
            "impl",
            "pub",
            "async",
            "await",
            "usize",
            "u32",
            "u64",
            "String",
            "Vec",
            "Option",
            "Result",
            "Some",
            "None",
            "self",
            "super",
            "crate",
            "match",
            "while",
            "for",
            "break",
            "continue",
            "tokenizer",
            "vocab",
            "merges",
            "prefix",
            "suffix",
            "corpus",
            "index",
            "positions",
            "parallel",
            "rayon",
            "atomic",
            "buffer",
            "slice",
            "offset",
            "weight",
            "count",
        ];
        let aff = [
            "", "_", "_mut", "_ref", "_len", "_idx", "_ptr", "_vec", "_map", "s", "ed", "ing",
            "er", "0", "1", "2", "16", "32", "64",
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..45_000usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let s1 = stems[i % stems.len()];
            let s2 = stems[(rng as usize) % stems.len()];
            let a1 = aff[((rng >> 16) as usize) % aff.len()];
            let a2 = aff[((rng >> 24) as usize) % aff.len()];
            let w = match i % 5 {
                0 => CompactString::from(format!("{s1}{a1}")),
                1 => CompactString::from(format!("{s1}_{s2}{a2}")),
                2 => CompactString::from(format!("{s2}{a1}_{i}")),
                3 => CompactString::from(format!("__{s1}_{a2}")),
                _ => CompactString::from(format!("{s1}{s2}{a1}")),
            };
            let freq = (1 + (45_000 / (i + 15))) as u64;
            *stems_map.entry(w).or_default() += freq;
        }
        stems_map.insert(CompactString::from("#"), 5000);
        stems_map.insert(CompactString::from("##"), 3500);
        stems_map.insert(CompactString::from("###"), 2400);
        stems_map.insert(CompactString::from("####"), 1200);
        stems_map.insert(CompactString::from("########"), 600);
        let mut code_entries: Vec<_> = stems_map.into_iter().collect();
        code_entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, pre, suf) in [
            ("CODE_WITH_###:plain", None, None),
            ("CODE_WITH_###:prefix(##)", Some("##"), None),
            ("CODE_WITH_###:suffix(</w>)", None, Some("</w>")),
            ("CODE_WITH_###:both(##+</w>)", Some("##"), Some("</w>")),
        ] {
            let mut tr = BpeTrainer::new(2, 16000);
            tr.show_progress = false;
            tr.continuing_subword_prefix = pre.map(str::to_owned);
            tr.end_of_word_suffix = suf.map(str::to_owned);
            let t0 = Instant::now();
            let (_, _, mut c) = engine::Corpus::build(&tr, &code_entries, &None).unwrap();
            let tc = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let (v, m, _) = tr.train_slice(&code_entries, None).unwrap();
            let tt = t1.elapsed().as_secs_f64() * 1000.0;
            let _ = &mut c;
            println!(
                "{name:<28} | corpus_only={tc:5.2}ms | FULL_TRAIN={tt:6.2}ms | vocab={} merges={}",
                v.len(),
                m.len()
            );
        }
    }
}
