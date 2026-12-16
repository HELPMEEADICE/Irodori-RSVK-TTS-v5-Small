use anyhow::{ensure, Result};
use regex::Regex;
use std::{path::Path, sync::LazyLock};
use unicode_normalization::UnicodeNormalization;

static TAGS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").unwrap());
static ELLIPSIS: LazyLock<Regex> = LazyLock::new(|| Regex::new("…{3,}").unwrap());

pub fn tag_dropout(text: &str) -> Option<String> {
    let s = TAGS.replace_all(text, "");
    (text != s && !s.trim().is_empty()).then(|| s.into_owned())
}

fn strip_brackets(mut s: &str) -> &str {
    while let Some(left) = s.chars().next() {
        let right = match left {
            '「' => '」',
            '『' => '』',
            '（' => '）',
            '【' => '】',
            '(' => ')',
            _ => break,
        };
        let Some(inner) = s.strip_prefix(left).and_then(|t| t.strip_suffix(right)) else {
            break;
        };
        let mut depth = 0i64;
        for c in inner.chars() {
            if c == left {
                depth += 1;
            }
            if c == right {
                depth -= 1;
            }
            if depth < 0 {
                return s;
            }
        }
        if depth != 0 {
            break;
        }
        s = inner;
    }
    s
}

/// Normalize the reading text while keeping complete annotation tags verbatim.
pub fn normalize(text: &str) -> String {
    let marker = (0xe000..=0x10ffff)
        .filter_map(char::from_u32)
        .find(|&c| !text.contains(c))
        .unwrap_or('\u{e000}');
    let mut tags = vec![];
    let protected = TAGS.replace_all(text, |m: &regex::Captures<'_>| {
        tags.push(m[0].to_owned());
        format!("{marker}{}{marker}", tags.len() - 1)
    });
    let s: String = protected
        .replace(r"\[n\]", "")
        .replace("[n]", "")
        .chars()
        .filter_map(|c| {
            Some(match c {
                '\t' | '　' => ' ',
                '？' => '?',
                '！' => '!',
                '♥' => '♡',
                '●' | '◯' | '〇' => '○',
                '▼'
                | '♀'
                | '♂'
                | '《'
                | '》'
                | '≪'
                | '≫'
                | ''
                | '①'..='⑥'
                | '⎯'
                | '⏤'
                | '─'
                | '━' => return None,
                '\u{02d7}' | '\u{2010}'..='\u{2012}' | '\u{2043}' | '\u{2212}' => '-',
                '\u{2015}' | '\u{2e3a}' | '\u{2e3b}' => '—',
                '～' | '〜' => 'ー',
                _ => c,
            })
        })
        .collect();
    let s = ELLIPSIS.replace_all(&s, "……");
    let mut s = strip_brackets(&s)
        .nfkc()
        .collect::<String>()
        .replace("...", "…")
        .replace("..", "…");
    for (i, tag) in tags.iter().enumerate() {
        s = s.replace(&format!("{marker}{i}{marker}"), tag);
    }
    s
}

pub struct Tokenizer(tokenizers::Tokenizer);
impl Tokenizer {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut t = tokenizers::Tokenizer::from_file(path).map_err(anyhow::Error::from_boxed)?;
        t.with_padding(None);
        t.with_truncation(None).map_err(anyhow::Error::from_boxed)?;
        ensure!(
            t.get_vocab_size(true) == 102414
                && t.token_to_id("<s>") == Some(1)
                && t.token_to_id("<pad>") == Some(3),
            "expected v5 Small tokenizer"
        );
        for (i, tag) in [
            "whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful",
        ]
        .iter()
        .enumerate()
        {
            for (j, prefix) in ["", "/"].iter().enumerate() {
                ensure!(
                    t.token_to_id(&format!("<{prefix}{tag}>")) == Some((102400 + 2 * i + j) as u32),
                    "control token mismatch: {tag}"
                );
            }
        }
        Ok(Self(t))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let normalized = normalize(text);
        ensure!(!normalized.trim().is_empty(), "empty text");
        self.encode_raw(&normalized, 1024)
    }
    pub fn encode_raw(&self, text: &str, limit: usize) -> Result<Vec<u32>> {
        let enc = self
            .0
            .encode(text, false)
            .map_err(anyhow::Error::from_boxed)?;
        ensure!(
            enc.len() < limit,
            "{} tokens including BOS exceed {limit}",
            enc.len() + 1
        );
        Ok(std::iter::once(1)
            .chain(enc.get_ids().iter().copied())
            .collect())
    }
    /// None represents the all-masked missing caption.
    pub fn caption(&self, kind: &str, text: &str) -> Result<Option<Vec<u32>>> {
        ensure!(matches!(kind, "Voice" | "Style"));
        if text.trim().is_empty() {
            return Ok(None);
        }
        self.encode_raw(&format!("{kind}: {text}"), 256).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reading_text() {
        assert_eq!(
            normalize("「（[？！]Ｈｅｌｌｏ！？………。）」"),
            "[？！]Hello!?……。"
        );
        assert_eq!(normalize("（Ａ）（Ｂ）"), "(A)(B)");
        assert_eq!(normalize("〇　●～①♥…"), "○ ○ー♡…");
        assert_eq!(
            tag_dropout("<soft>はい</soft>[laugh]").as_deref(),
            Some("はい")
        );
        assert_eq!(tag_dropout("[laugh]"), None);
    }
}
