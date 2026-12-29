#![deny(unsafe_code)]

//! Binary KV cache snapshot envelope (`KKV2`) for lossless session persistence.

/// Magic bytes identifying a Kestrel v2 binary KV cache snapshot.
pub const KV_SNAPSHOT_MAGIC: [u8; 4] = *b"KKV2";

/// Current snapshot envelope format version.
pub const KV_SNAPSHOT_VERSION: u8 = 1;

/// Fixed header length: magic (4) + version (1) + token_count (4) + kv_len (4).
const HEADER_LEN: usize = 4 + 1 + 4 + 4;

/// Encodes decoded token IDs and raw llama.cpp sequence KV state bytes into a `KKV2` envelope.
pub fn encode_kv_snapshot(tokens: &[i32], kv_bytes: &[u8]) -> Vec<u8> {
    let token_count = tokens.len() as u32;
    let kv_len = kv_bytes.len() as u32;
    let total_len = HEADER_LEN
        .saturating_add((token_count as usize).saturating_mul(4))
        .saturating_add(kv_len as usize);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&KV_SNAPSHOT_MAGIC);
    out.push(KV_SNAPSHOT_VERSION);
    out.extend_from_slice(&token_count.to_le_bytes());
    for &tok in tokens {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    out.extend_from_slice(&kv_len.to_le_bytes());
    out.extend_from_slice(kv_bytes);
    out
}

/// Decodes a `KKV2` envelope into `(tokens, kv_bytes)`.
///
/// Returns `None` if `bytes` does not start with `KKV2`, has an unsupported version,
/// or fails any bounds/length check (including legacy token-ID-only snapshots).
pub fn decode_kv_snapshot(bytes: &[u8]) -> Option<(Vec<i32>, &[u8])> {
    if bytes.len() < HEADER_LEN {
        return None;
    }
    if bytes.get(0..4)? != KV_SNAPSHOT_MAGIC {
        return None;
    }
    if *bytes.get(4)? != KV_SNAPSHOT_VERSION {
        return None;
    }

    let token_count = u32::from_le_bytes(bytes.get(5..9)?.try_into().ok()?) as usize;
    let tokens_byte_len = token_count.checked_mul(4)?;
    let tokens_end = 9usize.checked_add(tokens_byte_len)?;
    let kv_len_end = tokens_end.checked_add(4)?;
    if bytes.len() < kv_len_end {
        return None;
    }

    let mut tokens = Vec::with_capacity(token_count);
    for chunk in bytes.get(9..tokens_end)?.chunks_exact(4) {
        let id = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        tokens.push(id);
    }

    let kv_len = u32::from_le_bytes(bytes.get(tokens_end..kv_len_end)?.try_into().ok()?) as usize;
    let kv_end = kv_len_end.checked_add(kv_len)?;
    if kv_end != bytes.len() {
        return None;
    }

    let kv_bytes = bytes.get(kv_len_end..kv_end)?;
    Some((tokens, kv_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip_snapshot() {
        let tokens = vec![1, 42, -5, 32000];
        let kv_bytes = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02];
        let encoded = encode_kv_snapshot(&tokens, &kv_bytes);

        let (decoded_tokens, decoded_kv) = decode_kv_snapshot(&encoded).unwrap();
        assert_eq!(decoded_tokens, tokens);
        assert_eq!(decoded_kv, kv_bytes.as_slice());
    }

    #[test]
    fn test_roundtrip_empty_kv_bytes() {
        let tokens = vec![10, 20, 30];
        let encoded = encode_kv_snapshot(&tokens, &[]);

        let (decoded_tokens, decoded_kv) = decode_kv_snapshot(&encoded).unwrap();
        assert_eq!(decoded_tokens, tokens);
        assert!(decoded_kv.is_empty());
    }

    #[test]
    fn test_rejects_legacy_token_ids() {
        let legacy: Vec<u8> = [101u32, 102, 103, 104]
            .into_iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        assert!(decode_kv_snapshot(&legacy).is_none());
    }

    #[test]
    fn test_rejects_corrupt_or_truncated_headers() {
        assert!(decode_kv_snapshot(&[]).is_none());
        assert!(decode_kv_snapshot(b"KKV2\x01").is_none());

        let mut bad_version = encode_kv_snapshot(&[1], &[2, 3]);
        bad_version[4] = 99;
        assert!(decode_kv_snapshot(&bad_version).is_none());

        let mut truncated = encode_kv_snapshot(&[1, 2], &[3, 4, 5]);
        truncated.pop();
        assert!(decode_kv_snapshot(&truncated).is_none());

        let mut trailing_garbage = encode_kv_snapshot(&[1], &[2]);
        trailing_garbage.push(0xFF);
        assert!(decode_kv_snapshot(&trailing_garbage).is_none());
    }
}
