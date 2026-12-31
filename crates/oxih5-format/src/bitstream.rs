//! Numbers of any width packed without gaps, most significant bit first, as the
//! n-bit and scale-offset filters store them.

/// Reads numbers off a packed stream.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Position in bits.
    at: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    /// The next `bits` (up to 128) bits as a number, `None` past the end.
    pub(crate) fn read(&mut self, bits: usize) -> Option<u128> {
        let end = self.at.checked_add(bits)?;
        if end > self.data.len().checked_mul(8)? {
            return None;
        }
        let mut value = 0u128;
        while self.at < end {
            let within = self.at % 8;
            let take = (8 - within).min(end - self.at);
            let byte = self.data[self.at / 8] << within;
            value = (value << take) | u128::from(byte >> (8 - take));
            self.at += take;
        }
        Some(value)
    }
}

/// Appends numbers to a packed stream.
#[derive(Default)]
pub(crate) struct BitWriter {
    data: Vec<u8>,
    /// Bits used of the last byte, 0 when it is full.
    used: usize,
}

impl BitWriter {
    /// Append the low `bits` (up to 128) bits of `value`.
    pub(crate) fn write(&mut self, value: u128, mut bits: usize) {
        while bits > 0 {
            if self.used == 0 {
                self.data.push(0);
            }
            let take = (8 - self.used).min(bits);
            bits -= take;
            let part = ((value >> bits) & ((1 << take) - 1)) as u8;
            if let Some(last) = self.data.last_mut() {
                *last |= part << (8 - self.used - take);
            }
            self.used = (self.used + take) % 8;
        }
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_reads_back_and_the_first_bit_is_the_highest() {
        let mut w = BitWriter::default();
        let items = [
            (1u128, 1),
            (0b10, 2),
            (0x1FFFF, 17),
            (0, 5),
            (u128::MAX, 128),
            (7, 3),
        ];
        for (value, bits) in items {
            w.write(value, bits);
        }
        let data = w.finish();
        assert_eq!(data[0], 0b1101_1111);
        let mut r = BitReader::new(&data);
        for (value, bits) in items {
            assert_eq!(r.read(bits), Some(value), "{bits} bits");
        }
        assert_eq!(r.read(8), None);
    }
}
