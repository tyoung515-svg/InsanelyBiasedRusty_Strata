//! Native GGUF tokenizer supporting GPT-2 byte-level BPE and SentencePiece (llama / gemma-4).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use fancy_regex::Regex;
use strata_gguf::GgufFile;

use crate::{Result, TokenizerError};

// GGML token types (matches llama.cpp `llama_token_type`).
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_BYTE: i32 = 6;

const SPIECE_UNDERLINE: char = '\u{2581}'; // ▁

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VocabModel {
    Bpe,
    Spm,
}

/// Native GGUF tokenizer (GPT-2 byte-level BPE + SentencePiece).
#[derive(Clone)]
pub struct Tokenizer {
    model: VocabModel,
    vocab: Vec<String>,
    vocab_map: HashMap<String, i32>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    merges: HashMap<(String, String), usize>,
    /// Special/control tokens sorted by descending byte length for longest-match splitting.
    special_tokens: Vec<(String, i32)>,
    pre_regexes: Vec<Regex>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    bos_id: Option<i32>,
    eos_ids: Vec<i32>,
    pad_id: Option<i32>,
    unk_id: Option<i32>,
    add_bos_token: bool,
    add_eos_token: bool,
    add_space_prefix: bool,
    ignore_merges: bool,
    chat_template: Option<String>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("model", &self.model)
            .field("vocab_size", &self.vocab.len())
            .field("merges_len", &self.merges.len())
            .field("bos_id", &self.bos_id)
            .field("eos_ids", &self.eos_ids)
            .field("pad_id", &self.pad_id)
            .finish()
    }
}

/// Exact OpenAI GPT-2 byte <-> unicode bijection.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut next_cp: u32 = 256;

    for b in 0u16..=255u16 {
        let byte = b as u8;
        let ch = if is_direct[b as usize] {
            char::from(byte)
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b.insert(ch, byte);
    }

    (b2u, u2b)
}

fn compile_pre_regexes(pre: Option<&str>) -> Result<Vec<Regex>> {
    // Patterns match llama.cpp `llm_tokenizer_bpe::llm_tokenizer_bpe`.
    let patterns: &[&str] = match pre.unwrap_or("default") {
        "qwen2" | "qwen35" | "bailing" | "bailing2" | "bailing-moe" | "bailing_moe" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        "llama3" | "llama-bpe" | "falcon3" | "pixtral" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        "deepseek-llm" => &[
            r"[\r\n]",
            r"\s?[A-Za-zµÀ-ÖØ-öø-ÿ]+",
            r"\s?[!-/:-~]+",
            r"[一-龥ࠀ-一]+",
            r"[!-/:-~]+",
            r"\s+$",
            r"\s+",
        ],
        "deepseek-coder" => &[
            r"[\r\n]",
            r"\s?\p{L}+",
            r"\s?\p{P}+",
            r"[一-龥ࠀ-一]+",
            r"\p{N}",
        ],
        "gpt-2" | "mpt" | "starcoder" | "refact" => &[
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        ],
        _ => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
    };

    let mut out = Vec::with_capacity(patterns.len());
    for pat in patterns {
        let re = Regex::new(pat).map_err(|e| TokenizerError::Regex(format!("{pat}: {e}")))?;
        out.push(re);
    }
    Ok(out)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_str = gguf
            .get_string("tokenizer.ggml.model")
            .unwrap_or("gpt2");

        let model = match model_str {
            "gpt2" => VocabModel::Bpe,
            "llama" | "spm" | "gemma4" => VocabModel::Spm,
            other => return Err(TokenizerError::UnsupportedModel(other.to_string())),
        };

        let vocab = gguf
            .get_string_array("tokenizer.ggml.tokens")
            .ok_or_else(|| TokenizerError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let mut vocab_map = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            vocab_map.entry(tok.clone()).or_insert(i as i32);
        }

        let scores = gguf
            .get_f32_array("tokenizer.ggml.scores")
            .unwrap_or_else(|| vec![0.0; vocab.len()]);

        let token_types = gguf
            .get_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|| vec![TOKEN_TYPE_NORMAL; vocab.len()]);

        let mut merges = HashMap::new();
        if let Some(merge_list) = gguf.get_string_array("tokenizer.ggml.merges") {
            merges.reserve(merge_list.len());
            for (rank, entry) in merge_list.into_iter().enumerate() {
                if let Some((left, right)) = entry.split_once(' ') {
                    merges
                        .entry((left.to_string(), right.to_string()))
                        .or_insert(rank);
                }
            }
        }

        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let ttype = token_types.get(i).copied().unwrap_or(TOKEN_TYPE_NORMAL);
            if (ttype == TOKEN_TYPE_CONTROL || ttype == TOKEN_TYPE_USER_DEFINED) && !tok.is_empty() {
                special_tokens.push((tok.clone(), i as i32));
            }
        }
        // Longest-match first; tie-break by token id for determinism.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let pre = gguf.get_string("tokenizer.ggml.pre");
        let pre_regexes = if model == VocabModel::Bpe {
            compile_pre_regexes(pre)?
        } else {
            Vec::new()
        };

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();

        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").map(|v| v as i32);
        let eot_id = gguf.get_u32("tokenizer.ggml.eot_token_id").map(|v| v as i32);
        let pad_id = gguf.get_u32("tokenizer.ggml.pad_token_id").map(|v| v as i32);
        let unk_id = gguf.get_u32("tokenizer.ggml.unk_token_id").map(|v| v as i32);

        let mut eos_ids = Vec::new();
        if let Some(id) = eos_id {
            eos_ids.push(id);
        }
        if let Some(id) = eot_id {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }

        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(model == VocabModel::Spm);
        let add_eos_token = gguf
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(model == VocabModel::Spm);
        let ignore_merges = gguf
            .get_bool("tokenizer.ggml.ignore_merges")
            .unwrap_or(matches!(
                pre,
                Some("llama3" | "llama-bpe" | "smaug-bpe" | "falcon3")
            ));

        let chat_template = gguf
            .get_string("tokenizer.chat_template")
            .map(|s| s.to_string());

        Ok(Self {
            model,
            vocab,
            vocab_map,
            scores,
            token_types,
            merges,
            special_tokens,
            pre_regexes,
            byte_to_unicode,
            unicode_to_byte,
            bos_id,
            eos_ids,
            pad_id,
            unk_id,
            add_bos_token,
            add_eos_token,
            add_space_prefix,
            ignore_merges,
            chat_template,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn bos_token_id(&self) -> Option<i32> {
        self.bos_id
    }

    pub fn pad_token_id(&self) -> Option<i32> {
        self.pad_id
    }

    pub fn eos_tokens(&self) -> &[i32] {
        &self.eos_ids
    }

    pub fn is_eos(&self, id: i32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn find_token(&self, piece: &str) -> Option<i32> {
        self.vocab_map.get(piece).copied()
    }

    pub fn token_to_piece(&self, id: i32, special: bool) -> Vec<u8> {
        if id < 0 {
            return Vec::new();
        }
        let idx = id as usize;
        let Some(tok) = self.vocab.get(idx) else {
            return Vec::new();
        };
        let ttype = self.token_types.get(idx).copied().unwrap_or(TOKEN_TYPE_NORMAL);

        if !special && ttype == TOKEN_TYPE_CONTROL {
            return Vec::new();
        }
        if ttype == TOKEN_TYPE_CONTROL || ttype == TOKEN_TYPE_USER_DEFINED {
            return tok.as_bytes().to_vec();
        }

        match self.model {
            VocabModel::Bpe => {
                let mut out = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            }
            VocabModel::Spm => {
                if ttype == TOKEN_TYPE_BYTE || is_byte_token(tok) {
                    if let Some(b) = parse_byte_token(tok) {
                        return vec![b];
                    }
                }
                tok.replace(SPIECE_UNDERLINE, " ").into_bytes()
            }
        }
    }

    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_special && self.add_bos_token {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }

        if !text.is_empty() {
            let fragments = if parse_special && !self.special_tokens.is_empty() {
                self.partition_special(text)
            } else {
                vec![Fragment::Raw(text)]
            };

            let mut is_first_raw = true;
            for frag in fragments {
                match frag {
                    Fragment::Special(id) => {
                        out.push(id);
                    }
                    Fragment::Raw(chunk) => {
                        if !chunk.is_empty() {
                            match self.model {
                                VocabModel::Bpe => self.encode_bpe_fragment(chunk, &mut out),
                                VocabModel::Spm => {
                                    self.encode_spm_fragment(chunk, is_first_raw, &mut out);
                                }
                            }
                            is_first_raw = false;
                        }
                    }
                }
            }
        }

        if add_special && self.add_eos_token {
            if let Some(&eos) = self.eos_ids.first() {
                out.push(eos);
            }
        }

        out
    }

    pub fn decode(&self, ids: &[i32], special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_piece(id, special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Split `text` around special/control tokens using longest-match first
    /// (matching llama.cpp `tokenizer_st_partition`).
    fn partition_special<'a>(&self, text: &'a str) -> Vec<Fragment<'a>> {
        let mut frags = vec![Fragment::Raw(text)];

        for (st_str, st_id) in &self.special_tokens {
            if !text.contains(st_str.as_str()) {
                continue;
            }
            let mut next_frags = Vec::with_capacity(frags.len());
            for frag in frags {
                match frag {
                    Fragment::Special(id) => next_frags.push(Fragment::Special(id)),
                    Fragment::Raw(s) => {
                        let mut rest = s;
                        while let Some(pos) = rest.find(st_str.as_str()) {
                            if pos > 0 {
                                next_frags.push(Fragment::Raw(&rest[..pos]));
                            }
                            next_frags.push(Fragment::Special(*st_id));
                            rest = &rest[pos + st_str.len()..];
                        }
                        if !rest.is_empty() {
                            next_frags.push(Fragment::Raw(rest));
                        }
                    }
                }
            }
            frags = next_frags;
        }

        frags
    }

    fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if self.pre_regexes.is_empty() {
            return vec![text];
        }
        if self.pre_regexes.len() == 1 {
            let re = &self.pre_regexes[0];
            let mut pieces = Vec::new();
            let mut pos = 0;
            while pos < text.len() {
                match re.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos {
                            pieces.push(&text[pos..m.start()]);
                        }
                        if m.end() > m.start() {
                            pieces.push(&text[m.start()..m.end()]);
                            pos = m.end();
                        } else {
                            // Guard against zero-length match.
                            let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                            pieces.push(&text[pos..pos + ch_len]);
                            pos += ch_len;
                        }
                    }
                    _ => {
                        pieces.push(&text[pos..]);
                        break;
                    }
                }
            }
            return pieces;
        }

        // Sequential multi-regex splitting (e.g., deepseek-llm).
        let mut chunks = vec![text];
        for re in &self.pre_regexes {
            let mut next = Vec::new();
            for chunk in chunks {
                let mut pos = 0;
                while pos < chunk.len() {
                    match re.find_from_pos(chunk, pos) {
                        Ok(Some(m)) => {
                            if m.start() > pos {
                                next.push(&chunk[pos..m.start()]);
                            }
                            if m.end() > m.start() {
                                next.push(&chunk[m.start()..m.end()]);
                                pos = m.end();
                            } else {
                                let ch_len = chunk[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                                next.push(&chunk[pos..pos + ch_len]);
                                pos += ch_len;
                            }
                        }
                        _ => {
                            next.push(&chunk[pos..]);
                            break;
                        }
                    }
                }
            }
            chunks = next;
        }
        chunks
    }

    fn encode_bpe_fragment(&self, text: &str, out: &mut Vec<i32>) {
        let pieces = self.pre_tokenize(text);
        for piece in pieces {
            self.bpe_word(piece, out);
        }
    }

    fn bpe_word(&self, raw_piece: &str, out: &mut Vec<i32>) {
        if raw_piece.is_empty() {
            return;
        }

        // Convert raw UTF-8 bytes into GPT-2 unicode characters.
        let mut mapped = String::with_capacity(raw_piece.len() * 2);
        let mut syms: Vec<Sym> = Vec::with_capacity(raw_piece.len());

        for b in raw_piece.bytes() {
            let start = mapped.len();
            mapped.push(self.byte_to_unicode[b as usize]);
            let end = mapped.len();
            let idx = syms.len();
            syms.push(Sym {
                start,
                end,
                prev: if idx == 0 { -1 } else { (idx - 1) as isize },
                next: (idx + 1) as isize,
            });
        }

        if self.ignore_merges {
            if let Some(&id) = self.vocab_map.get(&mapped) {
                out.push(id);
                return;
            }
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        if syms.len() > 1 {
            // Min-heap keyed by (rank, left_idx).
            let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();
            for i in 0..syms.len() - 1 {
                let left = &mapped[syms[i].start..syms[i].end];
                let right = &mapped[syms[i + 1].start..syms[i + 1].end];
                if let Some(&rank) = self.merges.get(&(left.to_string(), right.to_string())) {
                    heap.push(Reverse((rank, i, syms[i].end - syms[i].start, syms[i + 1].end - syms[i + 1].start)));
                }
            }

            while let Some(Reverse((_rank, left_idx, left_len, right_len))) = heap.pop() {
                let right_idx = syms[left_idx].next;
                if right_idx < 0 {
                    continue;
                }
                let right_idx = right_idx as usize;

                // Validate both symbols are still alive and unchanged since queued.
                if syms[left_idx].end == syms[left_idx].start
                    || syms[right_idx].end == syms[right_idx].start
                    || (syms[left_idx].end - syms[left_idx].start) != left_len
                    || (syms[right_idx].end - syms[right_idx].start) != right_len
                {
                    continue;
                }

                // Merge right into left.
                syms[left_idx].end = syms[right_idx].end;
                syms[right_idx].end = syms[right_idx].start; // mark dead
                let next_idx = syms[right_idx].next;
                syms[left_idx].next = next_idx;
                if next_idx >= 0 {
                    syms[next_idx as usize].prev = left_idx as isize;
                }

                // Push new candidate pairs with prev and next.
                let prev_idx = syms[left_idx].prev;
                if prev_idx >= 0 {
                    let p = prev_idx as usize;
                    let a = &mapped[syms[p].start..syms[p].end];
                    let b = &mapped[syms[left_idx].start..syms[left_idx].end];
                    if let Some(&rank) = self.merges.get(&(a.to_string(), b.to_string())) {
                        heap.push(Reverse((
                            rank,
                            p,
                            syms[p].end - syms[p].start,
                            syms[left_idx].end - syms[left_idx].start,
                        )));
                    }
                }
                if next_idx >= 0 {
                    let n = next_idx as usize;
                    let a = &mapped[syms[left_idx].start..syms[left_idx].end];
                    let b = &mapped[syms[n].start..syms[n].end];
                    if let Some(&rank) = self.merges.get(&(a.to_string(), b.to_string())) {
                        heap.push(Reverse((
                            rank,
                            left_idx,
                            syms[left_idx].end - syms[left_idx].start,
                            syms[n].end - syms[n].start,
                        )));
                    }
                }
            }
        }

        // Emit surviving symbols.
        let mut cur: isize = 0;
        while cur >= 0 {
            let i = cur as usize;
            let piece = &mapped[syms[i].start..syms[i].end];
            if let Some(&id) = self.vocab_map.get(piece) {
                out.push(id);
            } else {
                // Fallback to individual GPT-2 unicode chars.
                for ch in piece.chars() {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.vocab_map.get(s) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_id {
                        out.push(unk);
                    }
                }
            }
            cur = syms[i].next;
        }
    }

    fn encode_spm_fragment(&self, text: &str, is_first_raw: bool, out: &mut Vec<i32>) {
        let mut norm = String::with_capacity(text.len() + 4);
        if is_first_raw && self.add_space_prefix {
            norm.push(SPIECE_UNDERLINE);
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push(SPIECE_UNDERLINE);
            } else {
                norm.push(ch);
            }
        }

        if norm.is_empty() {
            return;
        }

        let mut syms: Vec<Sym> = Vec::new();
        for (start, ch) in norm.char_indices() {
            let end = start + ch.len_utf8();
            let idx = syms.len();
            syms.push(Sym {
                start,
                end,
                prev: if idx == 0 { -1 } else { (idx - 1) as isize },
                next: (idx + 1) as isize,
            });
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        if syms.len() > 1 {
            // Max-heap by (score, Reverse(left_idx)).
            let mut heap: BinaryHeap<SpmBigram> = BinaryHeap::new();
            for i in 0..syms.len() - 1 {
                let merged = &norm[syms[i].start..syms[i + 1].end];
                if let Some(&id) = self.vocab_map.get(merged) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    heap.push(SpmBigram {
                        score,
                        left: i,
                        right: i + 1,
                        size: merged.len(),
                    });
                }
            }

            while let Some(bg) = heap.pop() {
                let left = bg.left;
                let right = bg.right;
                if syms[left].end == syms[left].start
                    || syms[right].end == syms[right].start
                    || syms[left].next != right as isize
                    || (syms[right].end - syms[left].start) != bg.size
                {
                    continue;
                }

                // Merge right into left.
                syms[left].end = syms[right].end;
                syms[right].end = syms[right].start;
                let next_idx = syms[right].next;
                syms[left].next = next_idx;
                if next_idx >= 0 {
                    syms[next_idx as usize].prev = left as isize;
                }

                let prev_idx = syms[left].prev;
                if prev_idx >= 0 {
                    let p = prev_idx as usize;
                    let merged = &norm[syms[p].start..syms[left].end];
                    if let Some(&id) = self.vocab_map.get(merged) {
                        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        heap.push(SpmBigram {
                            score,
                            left: p,
                            right: left,
                            size: merged.len(),
                        });
                    }
                }
                if next_idx >= 0 {
                    let n = next_idx as usize;
                    let merged = &norm[syms[left].start..syms[n].end];
                    if let Some(&id) = self.vocab_map.get(merged) {
                        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        heap.push(SpmBigram {
                            score,
                            left,
                            right: n,
                            size: merged.len(),
                        });
                    }
                }
            }
        }

        let mut cur: isize = 0;
        while cur >= 0 {
            let i = cur as usize;
            let piece = &norm[syms[i].start..syms[i].end];
            if let Some(&id) = self.vocab_map.get(piece) {
                out.push(id);
            } else {
                // <0xXX> byte fallback.
                for b in piece.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.vocab_map.get(&hex_tok) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_id {
                        out.push(unk);
                    }
                }
            }
            cur = syms[i].next;
        }
    }
}

enum Fragment<'a> {
    Raw(&'a str),
    Special(i32),
}

struct Sym {
    start: usize,
    end: usize,
    prev: isize,
    next: isize,
}

#[derive(Clone, Copy)]
struct SpmBigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left
    }
}

impl Eq for SpmBigram {}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

fn is_byte_token(tok: &str) -> bool {
    tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if is_byte_token(tok) {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}
