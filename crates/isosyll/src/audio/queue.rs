//! Callback-side fixed storage. This module has no device, clock, lock or I/O calls.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use rtrb::{Consumer, Producer, RingBuffer};

use super::{AudioError, NativeBatch};

pub(super) const FAULT_OVERFLOW: u8 = 1;
pub(super) const FAULT_DISCONNECT: u8 = 2;
pub(super) const FAULT_XRUN: u8 = 3;
pub(super) const FAULT_PERMISSION: u8 = 4;
pub(super) const FAULT_INVALID: u8 = 5;

#[derive(Clone, Copy)]
struct Frame {
    position: u64,
    pcm: i16,
    clipped: bool,
}

pub(super) struct Shared {
    pub(super) fault: AtomicU8,
    seen: AtomicU64,
}

impl Shared {
    pub(super) fn fail(&self, fault: u8) {
        // Retain the first failure. An ensuing disconnect must not hide an overflow.
        let _ = self
            .fault
            .compare_exchange(0, fault, Ordering::Release, Ordering::Relaxed);
    }
}

pub(super) struct Writer {
    producer: Producer<Frame>,
    shared: Arc<Shared>,
    channels: usize,
    partial: [i16; 2],
    partial_len: usize,
    partial_clipped: bool,
    next_frame: u64,
}

pub(super) struct Reader {
    consumer: Consumer<Frame>,
    pub(super) shared: Arc<Shared>,
    expected: u64,
}

pub(super) fn capture_queue(sample_rate: u32, channels: u16) -> (Writer, Reader) {
    // Capacity is native mono frames, so exactly two seconds for mono and stereo.
    let capacity = sample_rate as usize * 2;
    let (mut producer, mut consumer) = RingBuffer::new(capacity);
    // Vec::with_capacity alone leaves pages untouched. Fault them in before the
    // real-time callback starts, then leave the queue empty at absolute frame zero.
    for _ in 0..capacity {
        assert!(producer
            .push(Frame {
                position: 0,
                pcm: 0,
                clipped: false
            })
            .is_ok());
    }
    for _ in 0..capacity {
        assert!(consumer.pop().is_ok());
    }
    let shared = Arc::new(Shared {
        fault: AtomicU8::new(0),
        seen: AtomicU64::new(0),
    });
    (
        Writer {
            producer,
            shared: shared.clone(),
            channels: usize::from(channels),
            partial: [0; 2],
            partial_len: 0,
            partial_clipped: false,
            next_frame: 0,
        },
        Reader {
            consumer,
            shared,
            expected: 0,
        },
    )
}

/// Convert normalized finite input to PCM16. Rust's saturating float cast handles
/// out-of-range finite samples after explicit clipping; NaN/Inf are rejected.
pub(super) fn normalized_pcm(value: f64) -> Option<(i16, bool)> {
    if !value.is_finite() {
        return None;
    }
    let pcm = (value * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
    Some((pcm, pcm == i16::MIN || pcm == i16::MAX))
}

impl Writer {
    /// Bounded by the supplied callback slice; no allocation, locks or formatting.
    /// Partial interleaved frames are retained across arbitrary callback boundaries.
    pub(super) fn push<T: Copy>(
        &mut self,
        input: &[T],
        convert: impl Fn(T) -> Option<(i16, bool)>,
    ) {
        if self.shared.fault.load(Ordering::Acquire) != 0 {
            self.next_frame += (self.partial_len + input.len()) as u64 / self.channels as u64;
            self.partial_len = (self.partial_len + input.len()) % self.channels;
            self.shared.seen.store(self.next_frame, Ordering::Release);
            return;
        }
        for (offset, &sample) in input.iter().enumerate() {
            let Some((sample, clipped)) = convert(sample) else {
                self.shared.fail(FAULT_INVALID);
                self.shared.seen.store(self.next_frame, Ordering::Release);
                return;
            };
            self.partial[self.partial_len] = sample;
            self.partial_len += 1;
            self.partial_clipped |= clipped;
            if self.partial_len != self.channels {
                continue;
            }
            let pcm = if self.channels == 2 {
                ((i32::from(self.partial[0]) + i32::from(self.partial[1])) / 2) as i16
            } else {
                self.partial[0]
            };
            let frame = Frame {
                position: self.next_frame,
                pcm,
                clipped: self.partial_clipped,
            };
            self.next_frame += 1;
            self.partial_len = 0;
            self.partial_clipped = false;
            if self.producer.push(frame).is_err() {
                self.shared.fail(FAULT_OVERFLOW);
                // Keep an absolute count including the rest of this callback.
                let remaining = input.len() - offset - 1;
                self.next_frame += remaining as u64 / self.channels as u64;
                self.partial_len = remaining % self.channels;
                self.shared.seen.store(self.next_frame, Ordering::Release);
                return;
            }
        }
        self.shared.seen.store(self.next_frame, Ordering::Release);
    }
}

impl Reader {
    pub(super) fn backlog(&self) -> usize {
        self.consumer.slots()
    }

    pub(super) fn read(&mut self, max_frames: usize) -> Result<Option<NativeBatch>, AudioError> {
        let count = self.consumer.slots().min(max_frames);
        if count == 0 {
            return Ok(None);
        }
        let mut pcm = Vec::with_capacity(count);
        let mut clipped = false;
        for _ in 0..count {
            let frame = match self.consumer.pop() {
                Ok(frame) => frame,
                Err(_) => break,
            };
            if frame.position != self.expected {
                self.shared.fail(FAULT_XRUN);
                return Err(AudioError::Gap {
                    expected_frame: self.expected,
                    actual_frame: frame.position,
                    reason: "noncontiguous capture positions",
                });
            }
            self.expected += 1;
            pcm.push(frame.pcm);
            clipped |= frame.clipped;
        }
        Ok(Some(NativeBatch {
            pcm,
            frames: self.expected,
            clipped,
        }))
    }

    pub(super) fn failure(&self) -> Option<AudioError> {
        let fault = self.shared.fault.load(Ordering::Acquire);
        let gap = |reason| AudioError::Gap {
            expected_frame: self.expected,
            actual_frame: self.shared.seen.load(Ordering::Acquire),
            reason,
        };
        match fault {
            0 => None,
            FAULT_OVERFLOW => Some(gap("two-second capture queue overflowed")),
            FAULT_DISCONNECT => Some(AudioError::Disconnected),
            FAULT_PERMISSION => Some(AudioError::PermissionDenied),
            FAULT_INVALID => Some(gap("nonfinite capture sample")),
            _ => Some(gap("audio backend reported an input overrun")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_callback_boundaries_keep_stereo_frames_and_absolute_positions() {
        let (mut w, mut r) = capture_queue(44_100, 2);
        let input = [1_i16, 2, 3, 4, -5, 2, i16::MAX, i16::MIN];
        for piece in [&input[..1], &input[1..4], &input[4..7], &input[7..]] {
            w.push(piece, |s| Some((s, s == i16::MIN || s == i16::MAX)));
        }
        assert_eq!(r.backlog(), 4);
        let b = r.read(100).expect("test fixture").expect("test fixture");
        assert_eq!(b.pcm, [1, 3, -1, 0]);
        assert_eq!(b.frames, 4);
        assert!(b.clipped);
        assert!(r.failure().is_none());
    }

    #[test]
    fn overflow_retains_prefix_and_is_never_overwritten_by_disconnect() {
        let (mut w, mut r) = capture_queue(4, 1);
        w.push(&[7_i16; 12], |s| Some((s, false)));
        assert_eq!(r.backlog(), 8);
        r.shared.fail(FAULT_DISCONNECT);
        assert_eq!(
            r.read(8).expect("test fixture").expect("test fixture").pcm,
            [7; 8]
        );
        assert!(matches!(
            r.failure(),
            Some(AudioError::Gap {
                expected_frame: 8,
                actual_frame: 12,
                ..
            })
        ));
        w.push(&[8_i16; 2], |s| Some((s, false)));
        assert_eq!(r.backlog(), 0);
        assert!(matches!(
            r.failure(),
            Some(AudioError::Gap {
                actual_frame: 14,
                ..
            })
        ));
    }

    #[test]
    fn conversion_clamps_and_rejects_nonfinite_values() {
        assert_eq!(normalized_pcm(-1.0), Some((i16::MIN, true)));
        assert_eq!(normalized_pcm(2.0), Some((i16::MAX, true)));
        assert_eq!(normalized_pcm(0.5), Some((16384, false)));
        assert_eq!(normalized_pcm(32767.0 / 32768.0), Some((i16::MAX, true)));
        assert_eq!(normalized_pcm(f64::NAN), None);
        assert_eq!(normalized_pcm(f64::INFINITY), None);
    }

    #[test]
    fn overflow_counts_an_odd_stereo_callback_across_the_next_callback() {
        let (mut w, r) = capture_queue(2, 2);
        w.push(&[0_i16; 11], |s| Some((s, false)));
        assert!(matches!(
            r.failure(),
            Some(AudioError::Gap {
                actual_frame: 5,
                ..
            })
        ));
        w.push(&[0_i16], |s| Some((s, false)));
        assert!(matches!(
            r.failure(),
            Some(AudioError::Gap {
                actual_frame: 6,
                ..
            })
        ));
    }

    #[test]
    fn disconnect_permission_and_invalid_input_have_typed_failures() {
        let (_, r) = capture_queue(16_000, 1);
        r.shared.fail(FAULT_PERMISSION);
        assert_eq!(r.failure(), Some(AudioError::PermissionDenied));
        let (_, r) = capture_queue(16_000, 1);
        r.shared.fail(FAULT_DISCONNECT);
        assert_eq!(r.failure(), Some(AudioError::Disconnected));
        let (mut w, mut r) = capture_queue(16_000, 1);
        w.push(&[0.0, f64::NAN, 1.0], normalized_pcm);
        assert_eq!(
            r.read(10).expect("test fixture").expect("test fixture").pcm,
            [0]
        );
        assert!(matches!(
            r.failure(),
            Some(AudioError::Gap {
                reason: "nonfinite capture sample",
                ..
            })
        ));
    }

    #[test]
    fn discontinuous_positions_are_explicit() {
        let (mut w, mut r) = capture_queue(16_000, 1);
        w.next_frame = 9;
        w.push(&[1_i16], |s| Some((s, false)));
        assert!(matches!(
            r.read(1),
            Err(AudioError::Gap {
                expected_frame: 0,
                actual_frame: 9,
                ..
            })
        ));
    }
}
