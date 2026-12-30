//! Pure-Rust Adler-32 (RFC 1950) and SHA-1 (FIPS 180-4) implementations for DEX verification.

use crate::error::{DexError, DexErrorKind, DexResult};

const MOD_ADLER: u32 = 65_521;
/// Maximum number of bytes processed before reducing modulo 65521 to prevent `u32` overflow.
const ADLER_NMAX: usize = 5552;

/// Computes the Adler-32 checksum of `data` according to RFC 1950.
pub fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;

    for chunk in data.chunks(ADLER_NMAX) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }

    (b << 16) | a
}

/// Computes the SHA-1 digest of `data` according to FIPS 180-4.
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let mut process_block = |block: &[u8; 64]| {
        let mut w = [0u32; 80];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let off = i * 4;
            *slot =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    };

    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        process_block(block);
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    if rem.len() >= 56 {
        process_block(&tail);
        tail = [0u8; 64];
    }

    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    process_block(&tail);

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Verifies a logical DEX entry's Adler-32 checksum over
/// `[header_offset + 0x0C .. header_offset + file_size)`.
pub fn verify_dex_checksum(
    container: &[u8],
    header_offset: usize,
    file_size: usize,
    expected: u32,
) -> DexResult<bool> {
    if file_size < 0x0C {
        return Err(DexError::at(
            DexErrorKind::InvalidHeader,
            header_offset,
            format!("file_size {file_size:#x} is smaller than checksum start offset 0xc"),
        ));
    }
    let start = header_offset.checked_add(0x0C).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            header_offset,
            "checksum start overflow",
        )
    })?;
    let end = header_offset.checked_add(file_size).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            header_offset,
            "checksum end overflow",
        )
    })?;
    let slice = container.get(start..end).ok_or_else(|| {
        DexError::at(
            DexErrorKind::UnexpectedEof,
            start,
            format!(
                "checksum range [{start:#x}..{end:#x}) exceeds container length {:#x}",
                container.len()
            ),
        )
    })?;
    Ok(adler32(slice) == expected)
}

/// Verifies a logical DEX entry's SHA-1 signature over
/// `[header_offset + 0x20 .. header_offset + file_size)`.
pub fn verify_dex_signature(
    container: &[u8],
    header_offset: usize,
    file_size: usize,
    expected: &[u8; 20],
) -> DexResult<bool> {
    if file_size < 0x20 {
        return Err(DexError::at(
            DexErrorKind::InvalidHeader,
            header_offset,
            format!("file_size {file_size:#x} is smaller than signature start offset 0x20"),
        ));
    }
    let start = header_offset.checked_add(0x20).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            header_offset,
            "signature start overflow",
        )
    })?;
    let end = header_offset.checked_add(file_size).ok_or_else(|| {
        DexError::at(
            DexErrorKind::Overflow,
            header_offset,
            "signature end overflow",
        )
    })?;
    let slice = container.get(start..end).ok_or_else(|| {
        DexError::at(
            DexErrorKind::UnexpectedEof,
            start,
            format!(
                "signature range [{start:#x}..{end:#x}) exceeds container length {:#x}",
                container.len()
            ),
        )
    })?;
    Ok(&sha1(slice) == expected)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write;
            write!(&mut s, "{b:02x}").unwrap();
        }
        s
    }

    #[test]
    fn adler32_vectors() {
        assert_eq!(adler32(b""), 0x0000_0001);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b"a"), 0x0062_0062);
        // Exercise chunk boundary (ADLER_NMAX = 5552)
        let big = vec![0xFFu8; ADLER_NMAX * 2 + 123];
        let mut a: u32 = 1;
        let mut b: u32 = 0;
        for &byte in &big {
            a = (a + u32::from(byte)) % MOD_ADLER;
            b = (b + a) % MOD_ADLER;
        }
        assert_eq!(adler32(&big), (b << 16) | a);
    }

    #[test]
    fn sha1_rfc_vectors() {
        assert_eq!(
            to_hex(&sha1(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            to_hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            to_hex(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        // Exact 56-byte input (triggers two-block padding)
        assert_eq!(
            to_hex(&sha1(&[b'a'; 56])),
            "c2db330f6083854c99d4b5bfb6e8f29f201be699"
        );
        // Exact 64-byte input
        assert_eq!(
            to_hex(&sha1(&[b'a'; 64])),
            "0098ba824b5c16427bd7a1122a5a442a25ec644d"
        );
        // Multi-block input: 1000 bytes of 'a'
        assert_eq!(
            to_hex(&sha1(&[b'a'; 1000])),
            "291e9a6c66994949b57ba5e650361e98fc36b1ba"
        );
    }

    #[test]
    fn verify_checksum_and_signature_ranges() {
        let mut buf = vec![0xAAu8; 0x80];
        let sig = sha1(&buf[0x20..0x70]);
        buf[0x0C..0x20].copy_from_slice(&sig);
        let csum = adler32(&buf[0x0C..0x70]);
        buf[0x08..0x0C].copy_from_slice(&csum.to_le_bytes());

        assert!(verify_dex_checksum(&buf, 0, 0x70, csum).unwrap());
        assert!(!verify_dex_checksum(&buf, 0, 0x70, csum ^ 1).unwrap());
        assert!(verify_dex_signature(&buf, 0, 0x70, &sig).unwrap());
        assert!(!verify_dex_signature(&buf, 0, 0x70, &[0u8; 20]).unwrap());
    }
}
