//! Terminal escape-sequence sanitization and pure-Rust OSC-52 clipboard copy.
#![forbid(unsafe_code)]

use std::borrow::Cow;

const MAX_OSC52_BYTES: usize = 65_536;

/// Strip ESC/CSI/OSC sequences and control chars so untrusted text cannot hijack the TTY.
pub fn sanitize_display(input: &str) -> Cow<'_, str> {
    if !input.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for next in chars.by_ref() {
                        if ('@'..='~').contains(&next) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = chars.next();
                    while let Some(next) = chars.next() {
                        if next == '\x07' {
                            break;
                        }
                        if next == '\x1b' && chars.peek() == Some(&'\\') {
                            let _ = chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if ch == '\n' || ch == '\t' {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    Cow::Owned(out)
}

/// Build an OSC-52 clipboard write sequence (`\x1b]52;c;<base64>\x07`) safely capped at 64 KiB.
pub fn osc52_sequence(text: &str) -> String {
    let mut end = text.len().min(MAX_OSC52_BYTES);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let b64 = encode_base64(&text.as_bytes()[..end]);
    format!("\x1b]52;c;{b64}\x07")
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_csi_osc_and_control_bytes_without_touching_utf8() {
        assert_eq!(sanitize_display("plain text 猫"), "plain text 猫");
        assert_eq!(
            sanitize_display("hi\x1b[31m red\x1b[0m\x1b]0;title\x07\x08!"),
            "hi red!"
        );
    }

    #[test]
    fn osc52_encodes_valid_base64_and_caps_cleanly() {
        assert_eq!(osc52_sequence("hello"), "\x1b]52;c;aGVsbG8=\x07");
        let big = "猫".repeat(30_000);
        let seq = osc52_sequence(&big);
        assert!(seq.starts_with("\x1b]52;c;"));
        assert!(seq.ends_with('\x07'));
        assert!(seq.len() <= MAX_OSC52_BYTES * 2);
    }
}
