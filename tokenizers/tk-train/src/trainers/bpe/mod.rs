#![allow(clippy::map_entry)]

mod corpus;
mod fallback;
mod feed;
mod index;
#[cfg(feature = "parity-aware-bpe")]
pub mod parity_trainer;
mod positions;
mod word;
#[cfg(feature = "parity-aware-bpe")]
pub use parity_trainer::{ParityBpeTrainer, ParityBpeTrainerBuilder, ParityVariant};

use crate::Trainer;
use crate::progress::{ProgressBar, ProgressFormat, ProgressStyle};
use ahash::{AHashMap, AHashSet};
use compact_str::CompactString;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use tk_encode::Result;
use tk_encode::models::bpe::{BPE, BpeConfig, Merges, Pair, Vocab};
use tk_encode::vocab::bucket_added_vocabulary::AddedToken;
#[cfg(feature = "parity-aware-bpe")]
use word::{WithFirstLastIterator, Word};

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
            words: feed::WordCounts::default(),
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
    words: feed::WordCounts,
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
    let id = u32::try_from(id2w.len()).map_err(|_| "BPE vocabulary exceeds u32")?;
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

    fn finalize_progress(&self, p: &Option<ProgressBar>, final_len: usize, stage: &str) {
        if let Some(p) = p {
            p.set_length(final_len as u64);
            p.finish();
            println!();
        }
        self.emit_json_progress(stage, final_len, final_len);
    }

    fn update_progress(&self, p: &Option<ProgressBar>, len: usize, message: &'static str) {
        if let Some(p) = p {
            p.set_message(message);
            p.set_length(len as u64);
            p.reset();
        }
        self.emit_json_progress(message, 0, len);
    }

    pub(super) fn init_vocab<S: AsRef<str> + Sync>(
        &self,
        entries: &[(S, u64)],
    ) -> (AHashMap<CompactString, u32>, Vec<CompactString>) {
        let (mut w2id, mut id2w) = (
            AHashMap::with_capacity(self.vocab_size),
            Vec::with_capacity(self.vocab_size),
        );
        for token in &self.special_tokens {
            let _ = intern_token(&token.content, &mut w2id, &mut id2w);
        }
        let mut utf8 = [0u8; 4];
        if let Some(limit) = self.limit_alphabet {
            let mut alphabet: AHashMap<char, usize> = AHashMap::new();
            for (word, count) in entries {
                for c in word.as_ref().chars() {
                    *alphabet.entry(c).or_default() += *count as usize;
                }
            }
            for &c in &self.initial_alphabet {
                *alphabet.entry(c).or_default() = usize::MAX;
            }
            let mut kept: Vec<_> = alphabet.into_iter().collect();
            let to_remove = kept.len().saturating_sub(limit);
            if to_remove > 0 {
                kept.sort_unstable_by_key(|k| k.1);
                kept.drain(..to_remove);
            }
            kept.sort_unstable_by_key(|k| k.0 as u32);
            for (c, _) in kept {
                let _ = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w);
            }
        } else {
            let chunk = entries
                .len()
                .div_ceil(rayon::current_num_threads().max(1) * 4)
                .max(1);
            let add_char = |b: &mut [u64; 1024], h: &mut AHashSet<char>, c: char| {
                let u = c as u32;
                if u < 65_536 {
                    b[(u >> 6) as usize] |= 1u64 << (u & 63)
                } else {
                    h.insert(c);
                }
            };
            let empty = || (Box::new([0u64; 1024]), AHashSet::new());
            let (mut bmp, mut high) = entries
                .par_chunks(chunk)
                .fold(empty, |(mut b, mut h), sl| {
                    sl.iter()
                        .flat_map(|(w, _)| w.as_ref().chars())
                        .for_each(|c| add_char(&mut b, &mut h, c));
                    (b, h)
                })
                .reduce(empty, |(mut b0, mut h0), (b1, h1)| {
                    b0.iter_mut().zip(b1.iter()).for_each(|(x, y)| *x |= *y);
                    h0.extend(h1);
                    (b0, h0)
                });
            self.initial_alphabet
                .iter()
                .for_each(|&c| add_char(&mut bmp, &mut high, c));
            let mut astral: Vec<char> = high.into_iter().collect();
            astral.sort_unstable();
            for (wi, &w) in bmp.iter().enumerate() {
                let mut m = w;
                while m != 0 {
                    if let Some(c) = char::from_u32((wi as u32) * 64 + m.trailing_zeros()) {
                        let _ = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w);
                    }
                    m &= m - 1;
                }
            }
            for c in astral {
                let _ = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w);
            }
        }
        (w2id, id2w)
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

    pub(super) fn intern_initial_char(
        &self,
        c: char,
        is_first: bool,
        is_last: bool,
        buf: &mut String,
        w2id: &mut AHashMap<CompactString, u32>,
        id2w: &mut Vec<CompactString>,
    ) -> Result<Option<u32>> {
        let mut utf8 = [0u8; 4];
        let plain: &str = c.encode_utf8(&mut utf8);
        if !w2id.contains_key(plain) {
            return Ok(None);
        }
        let pre = self
            .continuing_subword_prefix
            .as_deref()
            .filter(|_| !is_first)
            .unwrap_or("");
        let suf = self
            .end_of_word_suffix
            .as_deref()
            .filter(|_| is_last)
            .unwrap_or("");
        if pre.is_empty() && suf.is_empty() {
            return intern_token(plain, w2id, id2w).map(|(id, _)| Some(id));
        }
        buf.clear();
        buf.extend([pre, plain, suf]);
        intern_token(buf, w2id, id2w).map(|(id, _)| Some(id))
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
        self.train_slice(&self.words.0, None)
    }

    pub fn do_train_entries(
        &self,
        entries: Vec<(CompactString, u64)>,
    ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        self.train_slice(&entries, None)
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
        let (mut w2id, mut id2w) = self.init_vocab(entries);
        let mut corpus = corpus::Corpus::build(self, entries, &mut w2id, &mut id2w, &progress)?;

        self.update_progress(&progress, entries.len(), "Count pairs");
        let mut index = index::PairIndex::build(&corpus, self.min_frequency, init_wm)?;
        self.finalize_progress(&progress, entries.len(), "Count pairs");

        self.update_progress(&progress, self.vocab_size, "Compute merges");
        let (mut merges, mut batch) = (Vec::new(), Vec::<(Pair, u32, positions::Positions)>::new());
        while w2id.len() < self.vocab_size {
            batch.clear();
            let cap = 256.min(self.vocab_size - w2id.len());
            while batch.len() < cap {
                let Some((pair, _)) = index.peek_certified() else {
                    break;
                };
                if !batch.is_empty()
                    && (pair.0 == pair.1
                        || batch
                            .iter()
                            .any(|&(p, _, _)| pair.0 == p.1 || pair.1 == p.0))
                {
                    break;
                }
                let tok = self.format_merge_token(pair, &id2w);
                let existed = w2id.get(tok.as_str()).copied();
                if !batch.is_empty() && existed.is_some() {
                    break;
                }
                if existed.is_some_and(|id| corpus.is_active(id)) {
                    index.retire();
                    return fallback::train_reuse(self, entries);
                }
                let (id, existed) = intern_token(&tok, &mut w2id, &mut id2w)?;
                let (_, pos) = index.pop_certified();
                corpus.activate(pair, id);
                merges.push((pair, id));
                batch.push((pair, id, pos));
                if pair.0 == pair.1 || existed {
                    break;
                }
            }
            if batch.is_empty() {
                if index.advance_watermark(&corpus)? {
                    continue;
                }
                break;
            }
            index.apply_rules(&mut corpus, &batch)?;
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
        self.words = feed::count(iterator, &process)?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::{BpeTrainer, Merges};
    use ahash::AHashMap;
    use compact_str::CompactString;
    use tk_encode::vocab::bucket_added_vocabulary::AddedToken;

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
        .iter()
        .cloned()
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
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
        assert_eq!(trained_vocab, expected_vocab);
    }

    #[test]
    fn parity_matrix_affixes_reuse_specials_limits_and_threads() {
        let mut reuse_words = AHashMap::new();
        reuse_words.insert(CompactString::from("🙂猫猫"), 1);
        reuse_words.insert(CompactString::from("猫a🙂猫猫aaa"), 1);
        let reuse_trainer = BpeTrainer::builder()
            .end_of_word_suffix("a".into())
            .special_tokens(
                ["ab", "aa", "##a", "a🙂", "ab"]
                    .into_iter()
                    .map(|s| AddedToken::from(s, true))
                    .collect(),
            )
            .initial_alphabet(['a', '猫'].into_iter().collect())
            .limit_alphabet(3)
            .max_token_length(Some(9))
            .min_frequency(1)
            .vocab_size(64)
            .show_progress(false)
            .build();
        let expected_reuse = super::fallback::train_reuse(
            &reuse_trainer,
            &reuse_words
                .iter()
                .map(|(w, &c)| (w.as_str(), c))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let actual_reuse = reuse_trainer.do_train(&reuse_words).unwrap();
        assert_eq!(actual_reuse.0, expected_reuse.0);
        assert_eq!(actual_reuse.1, expected_reuse.1);
        assert_eq!(actual_reuse.0["aaa"], 9);
        assert_eq!(actual_reuse.0["🙂猫猫a"], 10);

        let mut res_words = AHashMap::new();
        res_words.insert(CompactString::from("ade"), 6);
        res_words.insert(CompactString::from("ad"), 4);
        res_words.insert(CompactString::from("bc"), 6);
        let res_trainer = BpeTrainer::builder()
            .special_tokens(vec![AddedToken::from("ad", true)])
            .min_frequency(1)
            .vocab_size(16)
            .show_progress(false)
            .build();
        let exp_res = super::fallback::train_reuse(
            &res_trainer,
            &res_words
                .iter()
                .map(|(w, &c)| (w.as_str(), c))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let act_res = res_trainer.do_train(&res_words).unwrap();
        assert_eq!(act_res.0, exp_res.0);
        assert_eq!(act_res.1, exp_res.1);

        let mut cjk = AHashMap::new();
        for i in 0..600u32 {
            let c1 = char::from_u32(0x4E00 + (i % 320)).unwrap();
            let c2 = char::from_u32(0x4E00 + ((i * 7 + 3) % 320)).unwrap();
            let c3 = char::from_u32(0x4E00 + ((i * 13 + 5) % 320)).unwrap();
            let w = format!("{c1}{c1}{c1}{c2}{c3}{c1}{c2}");
            *cjk.entry(CompactString::from(w)).or_default() += u64::from((i % 11) + 1);
        }
        for (prefix, max_len) in [(None, None), (Some("##".to_string()), Some(4))] {
            let mut b = BpeTrainer::builder()
                .min_frequency(2)
                .vocab_size(500)
                .max_token_length(max_len)
                .show_progress(false);
            if let Some(p) = prefix {
                b = b.continuing_subword_prefix(p);
            }
            let trainer = b.build();
            let entries: Vec<_> = cjk.iter().map(|(w, &c)| (w.as_str(), c)).collect();
            let oracle = super::fallback::train_reuse(&trainer, &entries).unwrap();
            for threads in [1, 4] {
                let got = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| trainer.train_slice(&entries, Some(32)).unwrap());
                assert_eq!(got.0, oracle.0, "vocab mismatch at {threads} threads");
                assert_eq!(got.1, oracle.1, "merges mismatch at {threads} threads");
            }
        }
    }

    #[test]
    fn batch_priority_prefix_matches_serial_oracle_across_seeds() {
        for seed in 0..32u64 {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next_u32 = || {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
            };
            let alphabet = b"abcdef";
            let mut wc = AHashMap::new();
            for _ in 0..180 {
                let len = (next_u32() % 11 + 1) as usize;
                let s: String = (0..len)
                    .map(|_| alphabet[(next_u32() as usize) % alphabet.len()] as char)
                    .collect();
                let w = u64::from(next_u32() % 7);
                *wc.entry(CompactString::from(s)).or_default() += w;
            }
            let max_len = match seed % 3 {
                0 => None,
                1 => Some(4),
                _ => Some(6),
            };
            let mut b = BpeTrainer::builder()
                .min_frequency((seed % 2) + 1)
                .vocab_size(60)
                .max_token_length(max_len)
                .special_tokens(vec![
                    AddedToken::from("ab", true),
                    AddedToken::from("cde", true),
                ])
                .show_progress(false);
            if seed % 4 == 1 {
                b = b.continuing_subword_prefix("##".into());
            } else if seed % 4 == 2 {
                b = b.end_of_word_suffix("</w>".into());
            }
            let trainer = b.build();
            let entries: Vec<_> = wc.iter().map(|(w, &c)| (w.as_str(), c)).collect();
            let expected = super::fallback::train_reuse(&trainer, &entries).unwrap();
            for threads in [1, 4] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| trainer.train_slice(&entries, Some(16)).unwrap());
                assert_eq!(
                    actual.0, expected.0,
                    "seed {seed} vocab mismatch ({threads}t)"
                );
                assert_eq!(
                    actual.1, expected.1,
                    "seed {seed} merges mismatch ({threads}t)"
                );
            }
        }
    }
}
