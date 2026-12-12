//! Pure-Rust Aho-Corasick potential-difference BPE trie for live beam-search context biasing
//! (W4.1/W4.2: `--vocab` phrase lists and [`crate::commit::SessionLexicalMemory`]).
//!
//! Each node stores uncommitted prefix `potential`, permanent `emit_total`, and exact `max_delta`
//! upper bound for branch-and-bound pruning. Stepping `d_i = emit_total(u_i) + potential(u_i) -
//! potential(u_{i-1})` telescopes failed prefixes back to `0.0` while locking completed phrases.
//! Cross-ISA bit-exact (`f32`), zero decode allocations, `0 ns` when `None`.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use ultra_gp::TokenTable;

use crate::commit::{SessionLexicalMemory, SpmTokenizer};
use crate::model::Model;
use crate::EngineError;

#[derive(Debug, Clone)]
struct TrieNode {
    /// Sorted `(token_id, child_node_idx)` outgoing edges.
    children: Vec<(u32, u32)>,
    /// Aho-Corasick failure link.
    fail: u32,
    /// Uncommitted partial credit held at this node (`0.0` at root and at terminal nodes).
    potential: f32,
    /// Permanent phrase bonus emitted upon entering this node (including dict-link suffixes).
    emit_total: f32,
    /// Exact upper bound `>= max_{k in 0..vocab} step(self, k).1` for branch-and-bound pruning.
    max_delta: f32,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            fail: 0,
            potential: 0.0,
            emit_total: 0.0,
            max_delta: 0.0,
        }
    }

    #[inline]
    fn find_child(&self, tok: u32) -> Option<u32> {
        for &(t, child) in &self.children {
            if t == tok {
                return Some(child);
            }
            if t > tok {
                break;
            }
        }
        None
    }

    fn get_or_insert_child(&mut self, tok: u32, next_idx: u32) -> (u32, bool) {
        match self.children.binary_search_by_key(&tok, |&(t, _)| t) {
            Ok(pos) => (self.children[pos].1, false),
            Err(pos) => {
                self.children.insert(pos, (tok, next_idx));
                (next_idx, true)
            }
        }
    }
}

/// Immutable, `Arc`-shareable Aho-Corasick context-biasing trie for frame-synchronous beam search.
#[derive(Debug, Clone)]
pub struct ContextBiasTrie {
    vocab: usize,
    num_phrases: usize,
    nodes: Vec<TrieNode>,
    /// O(1) L1-resident transition table from root `0` (`root_next[tok] = next_node`).
    root_next: Vec<u32>,
}

impl ContextBiasTrie {
    /// Build a context-bias trie from explicit `(token_ids, bonus)` pairs.
    ///
    /// Duplicate token sequences keep the maximum finite positive bonus. Empty sequences or
    /// non-positive bonuses are rejected; out-of-range tokens return [`EngineError::Shape`].
    pub fn from_token_sequences(
        vocab: usize,
        entries: &[(Vec<u32>, f32)],
    ) -> Result<Self, EngineError> {
        if vocab == 0 {
            return Err(EngineError::Shape("context bias vocab must be > 0".into()));
        }
        let mut dedup: BTreeMap<&[u32], f32> = BTreeMap::new();
        for (seq, bonus) in entries {
            if seq.is_empty() {
                continue;
            }
            if !bonus.is_finite() || *bonus < 0.0 {
                return Err(EngineError::Format(format!(
                    "context bias bonus must be finite >= 0 (got {bonus})"
                )));
            }
            if *bonus == 0.0 {
                continue;
            }
            for &tok in seq {
                if (tok as usize) >= vocab {
                    return Err(EngineError::Shape(format!(
                        "context bias token id {tok} out of range 0..{vocab}"
                    )));
                }
            }
            dedup
                .entry(seq.as_slice())
                .and_modify(|cur| {
                    if *bonus > *cur {
                        *cur = *bonus;
                    }
                })
                .or_insert(*bonus);
        }

        let mut nodes = vec![TrieNode::new()];
        let mut terminal_bonus: Vec<f32> = vec![0.0];
        let mut depth: Vec<usize> = vec![0];
        let mut parent: Vec<usize> = vec![0];

        // 1. Insert all unique token sequences into the trie.
        let mut phrase_nodes: Vec<(Vec<usize>, f32)> = Vec::with_capacity(dedup.len());
        for (&seq, &bonus) in &dedup {
            let mut cur = 0usize;
            let mut path = Vec::with_capacity(seq.len());
            for &tok in seq {
                let next_idx = nodes.len() as u32;
                let (child, created) = nodes[cur].get_or_insert_child(tok, next_idx);
                if created {
                    nodes.push(TrieNode::new());
                    terminal_bonus.push(0.0);
                    depth.push(depth[cur] + 1);
                    parent.push(cur);
                }
                cur = child as usize;
                path.push(cur);
            }
            if bonus > terminal_bonus[cur] {
                terminal_bonus[cur] = bonus;
            }
            phrase_nodes.push((path, bonus));
        }

        // 2. Compute per-node committed ancestor bonus and incremental emit on trie edges.
        //    Because nodes were appended parent-before-child, `1..nodes.len()` is topological.
        let n = nodes.len();
        let mut committed = vec![0.0f32; n];
        let mut direct_emit = vec![0.0f32; n];
        let mut last_term_depth = vec![0usize; n];
        for u in 1..n {
            let p = parent[u];
            if terminal_bonus[u] > committed[p] {
                direct_emit[u] = terminal_bonus[u] - committed[p];
                committed[u] = terminal_bonus[u];
                last_term_depth[u] = depth[u];
            } else {
                committed[u] = committed[p];
                last_term_depth[u] = last_term_depth[p];
            }
        }

        // 3. Assign smooth partial-credit potential for non-terminal prefixes.
        //    Terminal nodes keep `potential = 0.0` so committed phrase credit is never rolled back.
        for (path, bonus) in &phrase_nodes {
            let term_u = *path.last().expect("non-empty phrase");
            let total_extra = *bonus;
            for &u in path {
                if u == term_u || terminal_bonus[u] > 0.0 {
                    continue;
                }
                let anc_d = last_term_depth[u];
                let anc_committed = committed[u];
                let rem = total_extra - anc_committed;
                if rem <= 0.0 {
                    continue;
                }
                let span = depth[term_u].saturating_sub(anc_d).max(1) as f32;
                let prog = depth[u].saturating_sub(anc_d) as f32;
                let cand_pot = rem * (prog / span);
                if cand_pot > nodes[u].potential {
                    nodes[u].potential = cand_pot;
                }
            }
        }

        // 4. Build Aho-Corasick failure links and O(1) root transition table via BFS.
        let mut root_next = vec![0u32; vocab];
        let mut q = VecDeque::new();
        for &(tok, child) in &nodes[0].children {
            root_next[tok as usize] = child;
            q.push_back(child as usize);
        }
        while let Some(u) = q.pop_front() {
            // Propagate dictionary/output emits along failure links (only for proper suffixes
            // that are not already part of the current node's trie ancestry).
            let f = nodes[u].fail as usize;
            nodes[u].emit_total = direct_emit[u].max(nodes[f].emit_total);
            // Collect children to avoid borrow conflict while setting failure links.
            let children: Vec<(u32, u32)> = nodes[u].children.clone();
            for (tok, child) in children {
                let mut cur = nodes[u].fail as usize;
                let next_fail = loop {
                    if let Some(c) = nodes[cur].find_child(tok) {
                        break c;
                    }
                    if cur == 0 {
                        break 0;
                    }
                    cur = nodes[cur].fail as usize;
                };
                nodes[child as usize].fail = next_fail;
                q.push_back(child as usize);
            }
        }

        // 5. Exact per-node `max_delta` upper bound over ALL tokens `0..vocab`.
        compute_max_delta(&mut nodes);

        Ok(Self {
            vocab,
            num_phrases: dedup.len(),
            nodes,
            root_next,
        })
    }

    /// Encode text phrases with an explicit [`SpmTokenizer`] and map pieces through [`TokenTable`].
    ///
    /// Phrases that cannot be tokenized cleanly into `1..vocab` are skipped silently so
    /// punctuation-only or OOV-symbol lines in a user vocabulary file never abort decoding.
    pub fn from_phrases_with_spm(
        tokens: &TokenTable,
        spm: &SpmTokenizer,
        phrases: &[(String, f32)],
    ) -> Result<Self, EngineError> {
        let piece_to_id = build_piece_to_id(tokens);
        let mut seqs = Vec::with_capacity(phrases.len());
        for (phrase, bonus) in phrases {
            let trimmed = phrase.trim();
            if trimmed.is_empty() || *bonus <= 0.0 {
                continue;
            }
            if let Some(ids) = encode_phrase_spm(trimmed, spm, &piece_to_id) {
                if !ids.is_empty() {
                    seqs.push((ids, *bonus));
                }
            }
        }
        Self::from_token_sequences(tokens.vocab_size(), &seqs)
    }

    /// Encode text phrases for `model`, using `<model.root>/bpe.model` when present and falling
    /// back to deterministic longest-piece tokenization over `model.tokens` otherwise.
    pub fn from_phrases(model: &Model, phrases: &[(String, f32)]) -> Result<Self, EngineError> {
        let bpe_path = model.root.join("bpe.model");
        if bpe_path.is_file() {
            let spm = SpmTokenizer::from_file(&bpe_path)?;
            return Self::from_phrases_with_spm(&model.tokens, &spm, phrases);
        }
        let piece_to_id = build_piece_to_id(&model.tokens);
        let mut seqs = Vec::with_capacity(phrases.len());
        for (phrase, bonus) in phrases {
            let trimmed = phrase.trim();
            if trimmed.is_empty() || *bonus <= 0.0 {
                continue;
            }
            if let Some(ids) = encode_phrase_greedy(trimmed, &piece_to_id) {
                if !ids.is_empty() {
                    seqs.push((ids, *bonus));
                }
            }
        }
        Self::from_token_sequences(model.tokens.vocab_size(), &seqs)
    }

    /// Parse a phrase vocabulary file (`phrase` or `phrase\tbonus` per line, ignoring `#` comments).
    pub fn parse_vocab_file(
        path: &Path,
        default_bonus: f32,
    ) -> Result<Vec<(String, f32)>, EngineError> {
        if !default_bonus.is_finite() || default_bonus < 0.0 {
            return Err(EngineError::Format(format!(
                "vocab default_bonus must be finite >= 0 (got {default_bonus})"
            )));
        }
        let content = std::fs::read_to_string(path)?;
        let mut phrases = Vec::new();
        for (line_no, raw) in content.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (phrase, bonus) = match line.split_once('\t') {
                Some((p, b_str)) => {
                    let b: f32 = b_str.trim().parse().map_err(|_| {
                        EngineError::Format(format!(
                            "{}:{}: invalid bias bonus '{}'",
                            path.display(),
                            line_no + 1,
                            b_str.trim()
                        ))
                    })?;
                    if !b.is_finite() || b < 0.0 {
                        return Err(EngineError::Format(format!(
                            "{}:{}: bias bonus must be finite >= 0 (got {b})",
                            path.display(),
                            line_no + 1
                        )));
                    }
                    (p.trim(), b)
                }
                None => (line, default_bonus),
            };
            if !phrase.is_empty() && bonus > 0.0 {
                phrases.push((phrase.to_owned(), bonus));
            }
        }
        Ok(phrases)
    }

    /// Load a phrase vocabulary file: one phrase per line, optional `TAB <bonus>` override,
    /// ignoring blank lines and `#` comments.
    pub fn from_vocab_file(
        model: &Model,
        path: &Path,
        default_bonus: f32,
    ) -> Result<Self, EngineError> {
        let phrases = Self::parse_vocab_file(path, default_bonus)?;
        Self::from_phrases(model, &phrases)
    }

    /// Drop all partial prefix credit (H311): a phrase earns its bonus only on completion.
    ///
    /// Every node's `potential` becomes `0.0` and `max_delta` is recomputed, so `step` returns
    /// exactly the completed-phrase `emit_total`. Completed-phrase credit is unchanged.
    #[must_use]
    pub fn without_prefix_credit(mut self) -> Self {
        for node in &mut self.nodes {
            node.potential = 0.0;
        }
        compute_max_delta(&mut self.nodes);
        self
    }

    /// Compile active recurring words from [`SessionLexicalMemory`] into a trie (`None` if empty).
    pub fn from_session_memory(
        model: &Model,
        mem: &SessionLexicalMemory,
    ) -> Result<Option<Self>, EngineError> {
        let map = mem.bias_map();
        if map.is_empty() {
            return Ok(None);
        }
        let phrases: Vec<(String, f32)> = map.into_iter().collect();
        let trie = Self::from_phrases(model, &phrases)?;
        if trie.is_empty() {
            Ok(None)
        } else {
            Ok(Some(trie))
        }
    }

    #[inline]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    #[inline]
    pub fn num_phrases(&self) -> usize {
        self.num_phrases
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_phrases == 0
    }

    /// Exact upper bound on `step(node, tok).1` across all `tok in 0..vocab`.
    #[inline]
    pub fn max_delta(&self, node: u32) -> f32 {
        self.nodes.get(node as usize).map_or(0.0, |n| n.max_delta)
    }

    /// Advance from `node` on token `tok`, returning `(next_node, score_delta)`.
    #[inline]
    pub fn step(&self, node: u32, tok: usize) -> (u32, f32) {
        if self.num_phrases == 0 || tok >= self.vocab {
            return (0, 0.0);
        }
        let u = node as usize;
        let u_pot = self.nodes[u].potential;
        let next = if u == 0 {
            self.root_next[tok]
        } else {
            let tok_u32 = tok as u32;
            let mut cur = u;
            loop {
                if let Some(c) = self.nodes[cur].find_child(tok_u32) {
                    break c;
                }
                cur = self.nodes[cur].fail as usize;
                if cur == 0 {
                    break self.root_next[tok];
                }
            }
        };
        let dst = &self.nodes[next as usize];
        let delta = dst.emit_total + dst.potential - u_pot;
        (next, delta)
    }
}

/// Exact per-node `max_delta` upper bound over ALL tokens `0..vocab`.
/// Every `step(u, k)` either matches a child of some node `a` on the failure chain
/// `u -> fail(u) -> ... -> 0`, or falls back to root `0` (`delta = -nodes[u].potential`).
fn compute_max_delta(nodes: &mut [TrieNode]) {
    for u in 0..nodes.len() {
        let u_pot = nodes[u].potential;
        let mut md = -u_pot;
        let mut a = u;
        loop {
            for &(_, child) in &nodes[a].children {
                let c = &nodes[child as usize];
                let d = c.emit_total + c.potential - u_pot;
                if d > md {
                    md = d;
                }
            }
            if a == 0 {
                break;
            }
            a = nodes[a].fail as usize;
        }
        nodes[u].max_delta = md;
    }
}

fn build_piece_to_id(tokens: &TokenTable) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    for id in 1..tokens.vocab_size() {
        if let Some(p) = tokens.piece(id) {
            if !p.starts_with('<') || !p.ends_with('>') {
                map.entry(p.to_owned()).or_insert(id as u32);
            }
        }
    }
    map
}

fn encode_phrase_spm(
    phrase: &str,
    spm: &SpmTokenizer,
    piece_to_id: &BTreeMap<String, u32>,
) -> Option<Vec<u32>> {
    spm.encode_pieces(phrase)?
        .into_iter()
        .map(|p| piece_to_id.get(p).copied())
        .collect()
}

fn encode_phrase_greedy(phrase: &str, piece_to_id: &BTreeMap<String, u32>) -> Option<Vec<u32>> {
    let mut upper = 0usize;
    let mut lower = 0usize;
    for p in piece_to_id.keys() {
        upper += p.chars().filter(|c| c.is_uppercase()).count();
        lower += p.chars().filter(|c| c.is_lowercase()).count();
    }
    let folded = if upper > lower {
        phrase.to_uppercase()
    } else if lower > upper {
        phrase.to_lowercase()
    } else {
        phrase.to_owned()
    };
    let words: Vec<&str> = folded.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let norm = format!("\u{2581}{}", words.join("\u{2581}"));
    let max_len = piece_to_id.keys().map(String::len).max().unwrap_or(1);
    let mut ids = Vec::new();
    let mut i = 0usize;
    while i < norm.len() {
        let mut matched = None;
        let max_end = (i + max_len).min(norm.len());
        for end in (i + 1..=max_end).rev() {
            if norm.is_char_boundary(end) {
                if let Some(&id) = piece_to_id.get(&norm[i..end]) {
                    matched = Some((end, id));
                    break;
                }
            }
        }
        let (end, id) = matched?;
        ids.push(id);
        i = end;
    }
    Some(ids)
}

#[cfg(test)]
#[path = "context_bias_tests.rs"]
mod tests;
