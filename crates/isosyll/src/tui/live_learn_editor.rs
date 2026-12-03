//! Cursor-aware inline transcript editor for the `[d]` Audio Bank drawer.
//! Supports character/word navigation, seed cycling across teacher/fast candidates,
//! and audio replay (`Ctrl+P` / `F2`) without leaving edit mode.
#![forbid(unsafe_code)]

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// Outcome of handling one key event while editing a snippet transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditorAction {
    Continue,
    SeedCycled(&'static str),
    ReplayAudio,
    Submit(String),
    Cancel,
}

#[derive(Debug, Clone, Default)]
pub struct InlineTextEditor {
    buf: String,
    cursor: usize,
    seeds: Vec<(&'static str, String)>,
    seed_idx: usize,
}

impl InlineTextEditor {
    /// Open the editor with ordered seed candidates; the first non-empty candidate is active.
    pub fn open(&mut self, candidates: Vec<(&'static str, String)>) {
        let mut dedup: Vec<(&'static str, String)> = Vec::new();
        for (label, text) in candidates {
            let trimmed = text.trim().to_owned();
            if trimmed.is_empty() {
                continue;
            }
            if !dedup.iter().any(|(_, existing)| existing == &trimmed) {
                dedup.push((label, trimmed));
            }
        }
        self.buf = dedup
            .first()
            .map(|(_, text)| text.clone())
            .unwrap_or_default();
        self.cursor = self.buf.len();
        self.seeds = dedup;
        self.seed_idx = 0;
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
        self.seeds.clear();
        self.seed_idx = 0;
    }

    #[cfg(test)]
    pub fn text(&self) -> &str {
        &self.buf
    }

    #[cfg(test)]
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.buf = text.into();
        self.cursor = self.buf.len();
    }

    pub fn cursor_byte(&self) -> usize {
        self.cursor.min(self.buf.len())
    }

    pub fn active_seed_label(&self) -> Option<&'static str> {
        self.seeds.get(self.seed_idx).map(|(label, _)| *label)
    }

    #[cfg(test)]
    pub fn seed_count(&self) -> usize {
        self.seeds.len()
    }

    /// Split buffer into `(before_cursor, cursor_char_or_space, after_cursor)` for rendering.
    pub fn split_for_render(&self) -> (&str, &str, &str) {
        let pos = self.cursor_byte();
        let before = &self.buf[..pos];
        let rest = &self.buf[pos..];
        match rest.chars().next() {
            Some(ch) => {
                let len = ch.len_utf8();
                (before, &rest[..len], &rest[len..])
            }
            None => (before, " ", ""),
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> EditorAction {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc => {
                self.clear();
                EditorAction::Cancel
            }
            KeyCode::Enter => {
                let text = self.buf.trim().to_owned();
                self.clear();
                EditorAction::Submit(text)
            }
            KeyCode::F(2) => EditorAction::ReplayAudio,
            KeyCode::Char('p') if ctrl => EditorAction::ReplayAudio,
            KeyCode::Tab => {
                if self.seeds.len() > 1 {
                    self.seed_idx = (self.seed_idx + 1) % self.seeds.len();
                    let (label, text) = &self.seeds[self.seed_idx];
                    self.buf = text.clone();
                    self.cursor = self.buf.len();
                    EditorAction::SeedCycled(label)
                } else {
                    EditorAction::Continue
                }
            }
            KeyCode::Home => {
                self.cursor = 0;
                EditorAction::Continue
            }
            KeyCode::End => {
                self.cursor = self.buf.len();
                EditorAction::Continue
            }
            KeyCode::Char('a') if ctrl => {
                self.cursor = 0;
                EditorAction::Continue
            }
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.buf.len();
                EditorAction::Continue
            }
            KeyCode::Char('u') if ctrl => {
                let pos = self.cursor_byte();
                self.buf.drain(..pos);
                self.cursor = 0;
                EditorAction::Continue
            }
            KeyCode::Char('k') if ctrl => {
                let pos = self.cursor_byte();
                self.buf.truncate(pos);
                EditorAction::Continue
            }
            KeyCode::Char('w') if ctrl => {
                let pos = self.cursor_byte();
                let start = prev_word_boundary(&self.buf, pos);
                self.buf.drain(start..pos);
                self.cursor = start;
                EditorAction::Continue
            }
            KeyCode::Left if ctrl || alt => {
                self.cursor = prev_word_boundary(&self.buf, self.cursor_byte());
                EditorAction::Continue
            }
            KeyCode::Right if ctrl || alt => {
                self.cursor = next_word_boundary(&self.buf, self.cursor_byte());
                EditorAction::Continue
            }
            KeyCode::Left => {
                self.cursor = prev_char_boundary(&self.buf, self.cursor_byte());
                EditorAction::Continue
            }
            KeyCode::Right => {
                self.cursor = next_char_boundary(&self.buf, self.cursor_byte());
                EditorAction::Continue
            }
            KeyCode::Backspace => {
                let pos = self.cursor_byte();
                if pos > 0 {
                    let prev = prev_char_boundary(&self.buf, pos);
                    self.buf.drain(prev..pos);
                    self.cursor = prev;
                }
                EditorAction::Continue
            }
            KeyCode::Delete => {
                let pos = self.cursor_byte();
                if pos < self.buf.len() {
                    let next = next_char_boundary(&self.buf, pos);
                    self.buf.drain(pos..next);
                }
                EditorAction::Continue
            }
            KeyCode::Char(c) if !ctrl && !c.is_control() => {
                let pos = self.cursor_byte();
                self.buf.insert(pos, c);
                self.cursor = pos + c.len_utf8();
                EditorAction::Continue
            }
            _ => EditorAction::Continue,
        }
    }
}

fn prev_char_boundary(s: &str, pos: usize) -> usize {
    let pos = pos.min(s.len());
    s[..pos]
        .char_indices()
        .next_back()
        .map_or(0, |(idx, _)| idx)
}

fn next_char_boundary(s: &str, pos: usize) -> usize {
    let pos = pos.min(s.len());
    s[pos..]
        .chars()
        .next()
        .map_or(s.len(), |ch| pos + ch.len_utf8())
}

fn prev_word_boundary(s: &str, pos: usize) -> usize {
    let mut idx = pos.min(s.len());
    while idx > 0 {
        let prev = prev_char_boundary(s, idx);
        if s[prev..idx].chars().all(char::is_whitespace) {
            idx = prev;
        } else {
            break;
        }
    }
    while idx > 0 {
        let prev = prev_char_boundary(s, idx);
        if s[prev..idx].chars().all(char::is_whitespace) {
            break;
        }
        idx = prev;
    }
    idx
}

fn next_word_boundary(s: &str, pos: usize) -> usize {
    let mut idx = pos.min(s.len());
    while idx < s.len() {
        let next = next_char_boundary(s, idx);
        if !s[idx..next].chars().all(char::is_whitespace) {
            idx = next;
        } else {
            break;
        }
    }
    while idx < s.len() {
        let next = next_char_boundary(s, idx);
        if s[idx..next].chars().all(char::is_whitespace) {
            idx = next;
        } else {
            break;
        }
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn supports_mid_string_cursor_navigation_word_jumps_and_utf8_edits() {
        let mut ed = InlineTextEditor::default();
        ed.open(vec![("Teacher", "hello brave world".into())]);
        assert_eq!(ed.text(), "hello brave world");
        assert_eq!(ed.cursor_byte(), 17);

        // Jump back one word ("world") and delete "brave " using Ctrl+W.
        ed.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT));
        assert_eq!(ed.split_for_render().1, "w");
        ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
        assert_eq!(ed.text(), "hello world");

        // Insert "café " at cursor mid-sentence and verify UTF-8 char boundaries.
        for ch in "café ".chars() {
            ed.handle_key(key(KeyCode::Char(ch)));
        }
        assert_eq!(ed.text(), "hello café world");
        ed.handle_key(key(KeyCode::Left));
        ed.handle_key(key(KeyCode::Backspace));
        assert_eq!(ed.text(), "hello caf world");

        // Home + Delete removes first character.
        ed.handle_key(key(KeyCode::Home));
        ed.handle_key(key(KeyCode::Delete));
        assert_eq!(ed.text(), "ello caf world");

        // Submit trims and clears.
        assert_eq!(
            ed.handle_key(key(KeyCode::Enter)),
            EditorAction::Submit("ello caf world".into())
        );
        assert!(ed.text().is_empty());
    }

    #[test]
    fn cycles_deduped_seeds_and_triggers_audio_replay_without_exiting() {
        let mut ed = InlineTextEditor::default();
        ed.open(vec![
            ("Teacher", "I'm teaching a class today.".into()),
            ("Teacher 2", "I'm teaching a class today.".into()),
            ("Fast", "I'M TEACHING A CLASS TO DAY".into()),
        ]);
        assert_eq!(ed.seed_count(), 2);
        assert_eq!(ed.active_seed_label(), Some("Teacher"));
        assert_eq!(
            ed.handle_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL)),
            EditorAction::ReplayAudio
        );
        assert_eq!(ed.handle_key(key(KeyCode::F(2))), EditorAction::ReplayAudio);
        assert_eq!(
            ed.handle_key(key(KeyCode::Tab)),
            EditorAction::SeedCycled("Fast")
        );
        assert_eq!(ed.text(), "I'M TEACHING A CLASS TO DAY");
        assert_eq!(
            ed.handle_key(key(KeyCode::Tab)),
            EditorAction::SeedCycled("Teacher")
        );
        assert_eq!(ed.text(), "I'm teaching a class today.");
    }
}
