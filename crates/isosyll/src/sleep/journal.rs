//! Fixed-allocation, absolute-coordinate PCM journal. The caller protects unread ranges.

pub(super) struct Journal {
    pcm: Box<[i16]>,
    end: u64,
    retained_start: u64,
}

impl Journal {
    pub(super) fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            pcm: vec![0; capacity].into_boxed_slice(),
            end: 0,
            retained_start: 0,
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.pcm.len()
    }

    pub(super) fn base(&self) -> u64 {
        self.end
            .saturating_sub(self.pcm.len() as u64)
            .max(self.retained_start)
    }

    pub(super) fn end(&self) -> u64 {
        self.end
    }

    pub(super) fn len(&self) -> usize {
        (self.end - self.base()) as usize
    }

    /// Forget an epoch's pre-roll without resetting absolute source coordinates.
    pub(super) fn clear_retained(&mut self) {
        self.retained_start = self.end;
    }

    pub(super) fn push(&mut self, sample: i16) -> Result<(), String> {
        let position = self.end;
        self.end = position
            .checked_add(1)
            .ok_or("capture sample counter exhausted")?;
        self.pcm[(position % self.pcm.len() as u64) as usize] = sample;
        Ok(())
    }

    pub(super) fn copy(&self, start: u64, output: &mut [i16]) -> Result<(), String> {
        let end = start
            .checked_add(output.len() as u64)
            .ok_or("journal copy range overflow")?;
        if start < self.base() || end > self.end {
            return Err(format!(
                "required PCM [{start},{end}) unavailable in journal [{},{})",
                self.base(),
                self.end
            ));
        }
        for (offset, sample) in output.iter_mut().enumerate() {
            *sample = self.pcm[((start + offset as u64) % self.pcm.len() as u64) as usize];
        }
        Ok(())
    }

    pub(super) fn audible_tail(&self, max_samples: usize) -> bool {
        let start = self.end.saturating_sub(max_samples as u64).max(self.base());
        let count = self.end - start;
        if count == 0 {
            return false;
        }
        let mut energy = 0_u64;
        let mut peak = 0_u32;
        for position in start..self.end {
            let sample = i32::from(self.pcm[(position % self.pcm.len() as u64) as usize]);
            energy += (i64::from(sample) * i64::from(sample)) as u64;
            peak = peak.max(sample.unsigned_abs());
        }
        peak >= 16 && energy >= count * 64
    }
}
