mod engine;
#[cfg(feature = "parity-aware-bpe")]
pub mod parity_trainer;
#[cfg(feature = "parity-aware-bpe")]
mod word;
#[cfg(feature = "parity-aware-bpe")]
pub use parity_trainer::{ParityBpeTrainer, ParityBpeTrainerBuilder, ParityVariant};
// Imported at module scope so `parity_trainer.rs` can resolve `super::{WithFirstLastIterator, Word}`.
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

/// Errors that can occur while training a [`BPE`] model with [`BpeTrainer`].
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BpeTrainerError {
    /// The vocabulary grew beyond the 30-bit token identifier space (`2^30 - 1` tokens).
    #[error("BPE vocabulary exceeds 2^30 - 1 tokens")]
    VocabularyTooLarge,
    /// The tokenized corpus exceeded the 31-bit symbol position space (`2^31 - 1` symbols).
    #[error("BPE tokenized corpus exceeds 2^31 - 1 symbols")]
    CorpusTooLarge,
    /// Aggregate pair frequency exceeded `2^63 - 1`.
    #[error("BPE pair frequency exceeds 2^63 - 1")]
    PairCountOverflow,
}

/// A `BpeTrainerBuilder` can be used to create a `BpeTrainer` with a custom
/// configuration.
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

impl BpeTrainerBuilder {
    /// Constructs a new `BpeTrainerBuilder`
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the expected minimum frequency
    #[must_use]
    pub fn min_frequency(mut self, frequency: u64) -> Self {
        self.0.min_frequency = frequency;
        self
    }

    /// Set the vocabulary size
    #[must_use]
    pub fn vocab_size(mut self, size: usize) -> Self {
        self.0.vocab_size = size;
        self
    }

    /// Set whether to show progress
    #[must_use]
    pub fn show_progress(mut self, show: bool) -> Self {
        self.0.show_progress = show;
        self
    }

    /// Set the progress output format
    ///
    /// Controls how progress information is reported during training.
    /// - `Indicatif` (default): Interactive terminal progress bars
    /// - `JsonLines`: Machine-readable JSON lines to stderr
    /// - `Silent`: No progress output
    #[must_use]
    pub fn progress_format(mut self, format: ProgressFormat) -> Self {
        self.0.progress_format = format;
        self
    }

    /// Set the special tokens
    #[must_use]
    pub fn special_tokens(mut self, tokens: Vec<AddedToken>) -> Self {
        self.0.special_tokens = tokens;
        self
    }

    /// Set whether to limit the alphabet
    #[must_use]
    pub fn limit_alphabet(mut self, limit: usize) -> Self {
        self.0.limit_alphabet = Some(limit);
        self
    }

    /// Set the initial alphabet
    #[must_use]
    pub fn initial_alphabet(mut self, alphabet: HashSet<char>) -> Self {
        let mut initial_alphabet = AHashSet::with_capacity(alphabet.len());
        initial_alphabet.extend(alphabet);
        self.0.initial_alphabet = initial_alphabet;
        self
    }

    /// Set the continuing_subword_prefix
    #[must_use]
    pub fn continuing_subword_prefix(mut self, prefix: String) -> Self {
        self.0.continuing_subword_prefix = Some(prefix);
        self
    }

    /// Set the end_of_word_suffix
    #[must_use]
    pub fn end_of_word_suffix(mut self, suffix: String) -> Self {
        self.0.end_of_word_suffix = Some(suffix);
        self
    }

    /// Set max_token_length
    #[must_use]
    pub fn max_token_length(mut self, max_token_length: Option<usize>) -> Self {
        self.0.max_token_length = max_token_length;
        self
    }

    /// Constructs the final BpeTrainer
    pub fn build(self) -> BpeTrainer {
        self.0
    }
}

/// In charge of training a `BPE` model
///
/// # Examples
///
/// ```
/// use tk_encode::models::bpe::{BPE, BpeConfig};
/// use tk_train::{BpeTrainer, Trainer};
///
/// let sequences = vec!["Hello", "World"];
///
/// let mut trainer = BpeTrainer::default();
/// trainer.show_progress = false;
/// trainer.feed(sequences.iter(), |s| Ok(vec![s.to_owned()])).unwrap();
///
/// // `BPE` has no empty state to train *into* -- it only exists once there is a
/// // vocabulary and a merge list -- so take the parts and build it.
/// let (vocab, merges, _special_tokens) = trainer.train_vocab().unwrap();
/// let mut config = BpeConfig::default();
/// config.vocab = vocab;
/// config.merges = merges;
/// let _model = BPE::from_config(config).unwrap();
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq)]
pub struct BpeTrainer {
    /// The minimum frequency a pair must have to produce a merge operation
    pub min_frequency: u64,
    /// The target vocabulary size
    pub vocab_size: usize,
    /// Whether to show progress while training
    pub show_progress: bool,
    /// Progress output format (Indicatif, JsonLines, or Silent)
    ///
    /// Skipped when (de)serializing, and read back as its `Default`: it only decides how progress
    /// is displayed.
    #[serde(skip)]
    pub progress_format: ProgressFormat,
    /// A list of special tokens that the model should know of
    #[serde(with = "crate::added_token_serde")]
    pub special_tokens: Vec<AddedToken>,
    /// Whether to limit the number of initial tokens that can be kept before computing merges
    pub limit_alphabet: Option<usize>,
    /// The initial alphabet we want absolutely to include. This allows to cover
    /// some characters that are not necessarily in the training set
    pub initial_alphabet: AHashSet<char>,
    /// An optional prefix to use on any subword that exist only behind another one
    pub continuing_subword_prefix: Option<String>,
    /// An optional suffix to characterize and end-of-word subword
    pub end_of_word_suffix: Option<String>,
    /// An optional parameter to limit the max length of any single token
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
        .ok_or(BpeTrainerError::VocabularyTooLarge)?;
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

    /// Setup a progress bar if asked to show progress (only for Indicatif format)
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

    /// Emit JSON progress line to stderr (for JsonLines format)
    fn emit_json_progress(&self, stage: &str, current: usize, total: usize) {
        if self.progress_format == ProgressFormat::JsonLines {
            eprintln!(r#"{{"stage":"{stage}","current":{current},"total":{total}}}"#);
        }
    }

    /// Set the progress bar in the finish state
    pub(super) fn finalize_progress(&self, p: &Option<ProgressBar>, final_len: usize, stage: &str) {
        if let Some(p) = p {
            p.set_length(final_len as u64);
            p.finish();
            println!();
        }
        self.emit_json_progress(stage, final_len, final_len);
    }

    /// Update the progress bar with the new provided length and message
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

    /// The runtime options a trained model is built with.
    ///
    /// The two affixes are the only settings a BPE trainer decides: everything else in
    /// [`BpeConfig`] describes how to *read* a model (unknown-token handling, dropout,
    /// caching) and is the reader's business, not the trainer's, so it stays at its default.
    fn model_options(&self) -> BpeConfig {
        let mut config = BpeConfig::default();
        config.continuing_subword_prefix = self.continuing_subword_prefix.clone();
        config.end_of_word_suffix = self.end_of_word_suffix.clone();
        config
    }

    #[inline]
    pub(super) fn format_merge_token(&self, pair: Pair, id2w: &[CompactString]) -> CompactString {
        let a = id2w[pair.0 as usize].as_str();
        let mut b = id2w[pair.1 as usize].as_str();
        if let Some(pre) = &self.continuing_subword_prefix
            && let Some(rest) = b.strip_prefix(pre)
        {
            b = rest;
        }
        let mut out = CompactString::with_capacity(a.len() + b.len());
        out.push_str(a);
        out.push_str(b);
        out
    }

    pub(super) fn finish_parts(
        &self,
        id2w: Vec<CompactString>,
        merges: Vec<(Pair, u32)>,
    ) -> (Vocab, Merges, Vec<AddedToken>) {
        let s = |id: u32| id2w[id as usize].to_string();
        let merges: Merges = merges.into_iter().map(|(p, _)| (s(p.0), s(p.1))).collect();
        let vocab = id2w
            .into_iter()
            .enumerate()
            .map(|(id, tok)| (tok.into_string(), id as u32))
            .collect();
        (vocab, merges, self.special_tokens.clone())
    }

    /// Train and hand back the raw parts, for a caller that wants them rather than a built model.
    ///
    /// The WordPiece trainer is the one caller: it trains a BPE and reinterprets the vocabulary as
    /// WordPiece pieces, so building a `BPE` first -- merge tables and all -- would be work
    /// thrown away.
    pub fn train_vocab(&self) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        self.do_train(&self.words)
    }

    /// Runs the training and returns the vocabulary and merge list it produced, plus the special
    /// tokens the caller has to add alongside them.
    ///
    /// It hands back `(Vocab, Merges)` rather than filling in a model because that pair *is* what a
    /// `tokenizer.json` stores, and `BPE` can only be built from it -- see
    /// [`BPE::from_config`]. The WordPiece trainer wants the vocabulary alone, so
    /// splitting the two also saves it building merge tables it would throw away.
    pub fn do_train(
        &self,
        word_counts: &AHashMap<CompactString, u64>,
    ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let words = word_counts
            .iter()
            .map(|(w, &c)| (w.as_str(), 0, c))
            .collect();
        self.train_words(words, None)
    }

    fn train_words(
        &self,
        words: Vec<(&str, u32, u64)>,
        init_wm: Option<u64>,
    ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let total_words = words.len();
        let progress = self.setup_progress();
        let (mut w2id, mut id2w, mut corpus) = engine::Corpus::build(self, words, &progress)?;
        let init_vocab = id2w.len() as u32;
        let budget = self.vocab_size.saturating_sub(id2w.len());

        self.update_progress(&progress, total_words, "Count pairs");
        let mut index = engine::PairIndex::build(
            &corpus,
            init_vocab,
            budget,
            self.min_frequency,
            init_wm,
            total_words,
            &progress,
        )?;
        self.finalize_progress(&progress, total_words, "Count pairs");

        self.update_progress(&progress, self.vocab_size, "Compute merges");
        let (mut merges, mut batch, mut seen_reuse) = (Vec::new(), Vec::new(), AHashSet::new());
        let (mut seen, mut gen_id) = (Vec::<(u32, u32)>::new(), 0u32);
        // Group consecutive merges into a prefix-commuting batch when they are pairwise
        // non-interfering in exact sequential BPE order:
        // 1. Self-overlapping pairs (`a == b`, e.g. `###`) alter parity counts and run solo.
        // 2. Boundary-adjacent pairs (`seen[a].1 == gen_id` or `seen[b].0 == gen_id`, e.g. `AB`
        //    followed by `BC` in `ABC`) compete for shared tokens and terminate the batch.
        // 3. String collisions with an existing token ID (`existed`) may boost a live token's
        //    pair counts immediately and therefore close (or stay out of) a multi-rule batch.
        // Note: no newly born pair `(u, id)` from `(a, b) -> id` can preempt a subsequent
        // batched pair `(c, d)`, because every `u a b` occurrence already contributed to `(u, a)`
        // with at least `count(u, id)` and shorter span; if `(u, id)` would outrank `(c, d)`,
        // `(u, a)` already preceded `(c, d)` in queue order and tripped `seen[a].0 == gen_id`.
        while w2id.len() < self.vocab_size {
            batch.clear();
            gen_id = gen_id.wrapping_add(1).max(1);
            if gen_id == 1 {
                seen.fill((0, 0));
            }
            seen.resize(id2w.len(), (0, 0));
            let (mut collided, mut added) = (None, 0u64);
            while w2id.len() < self.vocab_size {
                let Some((pair, _)) = index.peek_certified() else {
                    break;
                };
                if !batch.is_empty()
                    && (pair.0 == pair.1
                        || seen[pair.0 as usize].1 == gen_id
                        || seen[pair.1 as usize].0 == gen_id)
                {
                    break;
                }
                let tok = self.format_merge_token(pair, &id2w);
                if !batch.is_empty() && w2id.contains_key(tok.as_str()) {
                    break;
                }
                let (id, existed) = intern_token(&tok, &mut w2id, &mut id2w)?;
                let (_, pos) = index.pop_certified();
                (seen[pair.0 as usize].0, seen[pair.1 as usize].1) = (gen_id, gen_id);
                if existed && seen_reuse.is_empty() {
                    seen_reuse.extend(merges.iter().map(|&(p, _)| p));
                }
                if seen_reuse.is_empty() || seen_reuse.insert(pair) {
                    merges.push((pair, id));
                    added += 1;
                }
                batch.push((pair, id, pos));
                if pair.0 == pair.1 || existed {
                    collided = existed.then_some(id);
                    break;
                }
            }
            if batch.is_empty() {
                if index.advance_watermark(&corpus)? {
                    continue;
                }
                break;
            }
            index.apply_rules(&mut corpus, id2w.len(), &batch, collided)?;
            if let Some(p) = &progress {
                p.inc(added);
            }
            self.emit_json_progress("Compute merges", merges.len(), self.vocab_size);
        }
        index.retire();
        drop(w2id);
        self.finalize_progress(&progress, merges.len(), "Compute merges");
        Ok(self.finish_parts(id2w, merges))
    }
}

impl Trainer for BpeTrainer {
    type Model = BPE;

    /// Train a BPE model
    fn train(&self, model: &mut BPE) -> Result<Vec<AddedToken>> {
        let (vocab, merges, special_tokens) = self.train_vocab()?;
        let mut config = self.model_options();
        config.vocab = vocab;
        config.merges = merges;
        *model = BPE::from_config(config)?;
        Ok(special_tokens)
    }

    /// Whether we should show progress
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

    impl BpeTrainer {
        fn train_slice<S: AsRef<str>>(
            &self,
            entries: &[(S, u64)],
            init_wm: Option<u64>,
        ) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
            let words = entries.iter().map(|(w, c)| (w.as_ref(), 0, *c)).collect();
            self.train_words(words, init_wm)
        }
    }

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

    #[test]
    fn affix_tie_breaking_is_permutation_invariant() {
        let trainer = BpeTrainer::builder()
            .vocab_size(6)
            .min_frequency(1)
            .show_progress(false)
            .continuing_subword_prefix("##".into())
            .build();
        let forward = trainer.train_slice(&[("ab", 5), ("ac", 5)], None).unwrap();
        let reverse = trainer.train_slice(&[("ac", 5), ("ab", 5)], None).unwrap();
        assert_eq!(forward, reverse);
    }

    #[test]
    fn initial_alphabet_takes_precedence_under_limit_alphabet() {
        let init: HashSet<char> = ['z', 'y', 'x'].into_iter().collect();
        let trainer = BpeTrainer::builder()
            .vocab_size(10)
            .min_frequency(1)
            .show_progress(false)
            .initial_alphabet(init)
            .limit_alphabet(2)
            .build();
        let entries = [("ab", u64::MAX / 2), ("ab", u64::MAX / 2)];
        let expected = strict_bpe_oracle(&trainer, &entries);
        let actual = trainer.train_slice(&entries, None).unwrap();
        assert_eq!(actual, expected);
        assert!(actual.0.contains_key("x"));
        assert!(actual.0.contains_key("y"));
        assert!(!actual.0.contains_key("z"));
        assert!(!actual.0.contains_key("a"));

        // Single-char special tokens already in `w2id` remain authorized under `limit_alphabet`
        let sp_plain = BpeTrainer::builder()
            .vocab_size(3)
            .min_frequency(1)
            .show_progress(false)
            .special_tokens(vec![AddedToken::from("a", true)])
            .limit_alphabet(1)
            .build();
        let sp_entries = [("ab", 1u64), ("bb", 1)];
        let (v_sp, m_sp, _) = sp_plain.train_slice(&sp_entries, None).unwrap();
        assert_eq!((v_sp.clone(), m_sp.clone()), {
            let o = strict_bpe_oracle(&sp_plain, &sp_entries);
            (o.0, o.1)
        });
        assert_eq!(m_sp, vec![("a".to_owned(), "b".to_owned())]);
        assert!(v_sp.contains_key("ab"));

        let sp_affix = BpeTrainer::builder()
            .vocab_size(5)
            .min_frequency(1)
            .show_progress(false)
            .special_tokens(vec![AddedToken::from("a", true)])
            .continuing_subword_prefix("##".into())
            .limit_alphabet(1)
            .build();
        let sp_affix_entries = [("ba", 2u64), ("bb", 3)];
        let (v_spa, m_spa, _) = sp_affix.train_slice(&sp_affix_entries, None).unwrap();
        assert_eq!((v_spa.clone(), m_spa.clone()), {
            let o = strict_bpe_oracle(&sp_affix, &sp_affix_entries);
            (o.0, o.1)
        });
        assert!(v_spa.contains_key("##a"));
    }

    // Reference implementation of Sennrich et al. (2016) all-occurrences BPE for differential testing.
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
            .map(|&c| (c, (0x80u8, 0u64)))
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
        let mut all_chars: Vec<(char, u8, u64)> =
            cmap.into_iter().map(|(c, (m, f))| (c, m, f)).collect();
        all_chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
        let mut chars = all_chars.clone();
        if let Some(lim) = tr.limit_alphabet
            && chars.len() > lim
        {
            chars.sort_unstable_by_key(|&(c, m, f)| {
                let in_init = (m & 0x80) != 0;
                (!in_init, Reverse(if in_init { 0 } else { f }), c as u32)
            });
            chars.truncate(lim);
        }
        chars.sort_unstable_by_key(|&(c, _, _)| c as u32);
        let mut utf8 = [0u8; 4];
        for &(c, _, _) in &chars {
            let _ = intern_token(c.encode_utf8(&mut utf8), &mut w2id, &mut id2w).unwrap();
        }
        let kept: AHashSet<char> = all_chars
            .iter()
            .map(|&(c, _, _)| c)
            .filter(|c| w2id.contains_key(c.encode_utf8(&mut utf8)))
            .collect();
        for (r, &is_dec) in dec.iter().enumerate().skip(1) {
            if !is_dec {
                continue;
            }
            let (p, s) = (
                if (r & 1) != 0 { pre } else { "" },
                if (r & 2) != 0 { suf } else { "" },
            );
            for &(c, mask, _) in &all_chars {
                if kept.contains(&c) && (mask & (1 << r)) != 0 {
                    let tok = format!("{p}{c}{s}");
                    let _ = intern_token(&tok, &mut w2id, &mut id2w).unwrap();
                }
            }
        }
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
                    if max_len >= 2 && (span_sum <= 2 || span_sum < max_len) {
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
                        && max_len >= 2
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
        tr.finish_parts(id2w, merges)
    }

    #[test]
    fn high_min_frequency_unbounded_vocab_max_len_1_and_large_doc_feed() {
        // 1. min_frequency > 64 under combinatorial watermark (`max_pairs > budget * 16`)
        let mut counts: AHashMap<CompactString, u64> = ('!'..='z')
            .enumerate()
            .map(|(i, c)| {
                (
                    CompactString::from(format!("{c}{}", (b'!' + (i as u8 % 80)) as char)),
                    3,
                )
            })
            .collect();
        counts.insert("ab".into(), 120);
        counts.insert("zero_weight_ghost".into(), 0);
        let hi_freq = BpeTrainer::builder()
            .show_progress(false)
            .min_frequency(100)
            .vocab_size(95)
            .build();
        let (_, merges, _) = hi_freq.do_train(&counts).unwrap();
        assert_eq!(merges, vec![("a".to_owned(), "b".to_owned())]);

        // 2. vocab_size = usize::MAX ("merge until min_frequency exhausted") without capacity panic
        let unbounded = BpeTrainer::builder()
            .show_progress(false)
            .min_frequency(100)
            .vocab_size(usize::MAX)
            .build();
        let (_, merges_inf, _) = unbounded.do_train(&counts).unwrap();
        assert_eq!(merges_inf, vec![("a".to_owned(), "b".to_owned())]);

        // 3. max_token_length = Some(1) and Some(0) never emit 2-char merges
        for cap in [0usize, 1] {
            let t1 = BpeTrainer::builder()
                .show_progress(false)
                .min_frequency(1)
                .vocab_size(32)
                .max_token_length(Some(cap))
                .build();
            let (v1, m1, _) = t1.train_slice(&[("abcd", 10), ("abab", 10)], None).unwrap();
            assert!(m1.is_empty());
            assert!(v1.keys().all(|tok| tok.chars().count() <= 1));
        }

        // 4. limit_alphabet dropping leading char preserves upstream `with_first_and_last` role
        let lim_affix = BpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .vocab_size(10)
            .limit_alphabet(2)
            .continuing_subword_prefix("##".into())
            .build();
        let entries = [("ab", 10u64), ("#ab", 1)];
        let (v_lim, m_lim, _) = lim_affix.train_slice(&entries, None).unwrap();
        assert_eq!((v_lim.clone(), m_lim), {
            let o = strict_bpe_oracle(&lim_affix, &entries);
            (o.0, o.1)
        });
        assert!(v_lim.contains_key("##a"));

        // 5. Large (> 256 KiB) documents in `feed` parallelize deterministically and overwrite on reuse
        let big_doc = "alpha beta gamma delta ".repeat(16_000);
        let docs = [big_doc.clone(), big_doc];
        let split = |s: &str| Ok(s.split_whitespace().map(str::to_owned).collect());
        let run_feed = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut tr = BpeTrainer::new(2, 64);
                    tr.show_progress = false;
                    tr.feed(["stale_only stale_only"].iter(), split).unwrap();
                    tr.feed(docs.iter(), split).unwrap();
                    tr.train_vocab().unwrap()
                })
        };
        let (v_1t, m_1t, _) = run_feed(1);
        let (v_4t, m_4t, _) = run_feed(4);
        assert_eq!((v_1t.clone(), m_1t), (v_4t, m_4t));
        assert!(!v_1t.contains_key("s"));
    }

    #[test]
    fn strict_bpe_matches_reference_oracle_across_500_seeds() {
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
            if seed % 7 == 0 {
                b = b.initial_alphabet(['d', '🙂', 'z'].into_iter().collect());
            }
            if seed % 5 == 0 {
                b = b.max_token_length(Some((((seed / 5) % 5) + 1) as usize));
            }
            if seed % 6 == 0 {
                b = b.special_tokens(vec![
                    AddedToken::from("b", true),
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

            let mut cfg = BpeConfig::default();
            cfg.vocab = parallel.0;
            cfg.merges = parallel.1;
            cfg.continuing_subword_prefix = trainer.continuing_subword_prefix.clone();
            cfg.end_of_word_suffix = trainer.end_of_word_suffix.clone();
            BPE::from_config(cfg)
                .unwrap_or_else(|e| panic!("BPE::from_config failed on seed {seed}: {e}"));
        }
    }
}
