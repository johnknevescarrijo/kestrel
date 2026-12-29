#![deny(unsafe_code)]

//! Pure-Rust bounds-checked GGUF v2/v3 metadata header reader.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::LlamaError;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_COUNT: u64 = 1_000_000;
const MAX_KEY_LEN: usize = 4 * 1024;
const MAX_STRING_LEN: usize = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_DEPTH: u8 = 8;

/// Extracted metadata fields from a GGUF model header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufMetadata {
    /// Model architecture identifier from `general.architecture` (e.g. `"llama"`, `"qwen2"`).
    pub architecture: Option<String>,
    /// Embedded chat template from `tokenizer.chat_template`.
    pub chat_template: Option<String>,
}

/// Reads metadata fields from a GGUF v2 or v3 file header without loading tensor weights.
pub fn read_gguf_metadata(path: &Path) -> Result<GgufMetadata, LlamaError> {
    let file =
        File::open(path).map_err(|err| load_err(path, format!("cannot open file: {err}")))?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|err| load_err(path, format!("failed to read GGUF magic: {err}")))?;
    if &magic != GGUF_MAGIC {
        return Err(load_err(
            path,
            format!(
                "invalid GGUF magic bytes: expected {:?}, got {:?}",
                GGUF_MAGIC, magic
            ),
        ));
    }

    let version =
        read_u32(&mut reader).map_err(|e| load_err(path, format!("invalid version: {e}")))?;
    if version != 2 && version != 3 {
        return Err(load_err(
            path,
            format!("unsupported GGUF version {version}; expected 2 or 3"),
        ));
    }

    let _tensor_count =
        read_u64(&mut reader).map_err(|e| load_err(path, format!("invalid tensor_count: {e}")))?;
    let kv_count = read_u64(&mut reader)
        .map_err(|e| load_err(path, format!("invalid metadata_kv_count: {e}")))?;

    if kv_count > MAX_KV_COUNT {
        return Err(load_err(
            path,
            format!("metadata_kv_count {kv_count} exceeds safety limit {MAX_KV_COUNT}"),
        ));
    }

    let mut metadata = GgufMetadata::default();

    for idx in 0..kv_count {
        let key = read_string(&mut reader, MAX_KEY_LEN)
            .map_err(|e| load_err(path, format!("failed to read metadata key #{idx}: {e}")))?;
        let value_type = read_u32(&mut reader)
            .map_err(|e| load_err(path, format!("failed to read value type for '{key}': {e}")))?;

        match key.as_str() {
            "general.architecture" if value_type == 8 => {
                let val = read_string(&mut reader, MAX_STRING_LEN)
                    .map_err(|e| load_err(path, format!("invalid string for '{key}': {e}")))?;
                metadata.architecture = Some(val);
            }
            "tokenizer.chat_template" if value_type == 8 => {
                let val = read_string(&mut reader, MAX_STRING_LEN)
                    .map_err(|e| load_err(path, format!("invalid string for '{key}': {e}")))?;
                metadata.chat_template = Some(val);
            }
            _ => {
                skip_value(&mut reader, value_type, 0).map_err(|e| {
                    load_err(
                        path,
                        format!("failed to skip value for '{key}' (type {value_type}): {e}"),
                    )
                })?;
            }
        }
    }

    Ok(metadata)
}

fn load_err(path: &Path, reason: String) -> LlamaError {
    LlamaError::LoadModel {
        path: path.display().to_string(),
        reason,
    }
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read>(reader: &mut R, max_len: usize) -> io::Result<String> {
    let len = read_u64(reader)?;
    let len_usize = usize::try_from(len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "string length overflows usize"))?;
    if len_usize > max_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("string length {len_usize} exceeds limit {max_len}"),
        ));
    }
    let mut buf = vec![0u8; len_usize];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid UTF-8: {e}")))
}

fn skip_bytes<R: Read + Seek>(reader: &mut R, n: u64) -> io::Result<()> {
    let offset = i64::try_from(n)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "skip length overflows i64"))?;
    reader.seek(SeekFrom::Current(offset))?;
    Ok(())
}

fn fixed_scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2),     // u16, i16
        4..=6 => Some(4),     // u32, i32, f32
        10..=12 => Some(8),   // u64, i64, f64
        _ => None,
    }
}

fn skip_value<R: Read + Seek>(reader: &mut R, value_type: u32, depth: u8) -> io::Result<()> {
    if let Some(size) = fixed_scalar_size(value_type) {
        return skip_bytes(reader, size);
    }

    match value_type {
        8 => {
            // String
            let len = read_u64(reader)?;
            if len > MAX_STRING_LEN as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("string length {len} exceeds limit {MAX_STRING_LEN}"),
                ));
            }
            skip_bytes(reader, len)
        }
        9 => {
            // Array
            if depth >= MAX_ARRAY_DEPTH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("array nesting depth exceeds limit {MAX_ARRAY_DEPTH}"),
                ));
            }
            let elem_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if count > MAX_ARRAY_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("array length {count} exceeds limit {MAX_ARRAY_LEN}"),
                ));
            }
            if let Some(elem_size) = fixed_scalar_size(elem_type) {
                let total = count.checked_mul(elem_size).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "array byte size overflow")
                })?;
                return skip_bytes(reader, total);
            }
            for _ in 0..count {
                skip_value(reader, elem_type, depth + 1)?;
            }
            Ok(())
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF metadata value type {other}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn write_temp_file(name: &str, bytes: &[u8]) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "kestrel_gguf_{}_{}_{}.gguf",
            name,
            std::process::id(),
            nanos
        ));
        fs::write(&path, bytes).unwrap();
        path
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_read_gguf_metadata_valid_v3_with_mixed_types() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&6u64.to_le_bytes()); // kv_count

        // 1. bool
        push_str(&mut buf, "general.quantized");
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(1u8);

        // 2. u32
        push_str(&mut buf, "llama.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4096u32.to_le_bytes());

        // 3. array of strings
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // elem type string
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 elements
        push_str(&mut buf, "<s>");
        push_str(&mut buf, "</s>");

        // 4. general.architecture (string)
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen2");

        // 5. array of f32
        push_str(&mut buf, "tokenizer.ggml.scores");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes()); // elem type f32
        buf.extend_from_slice(&3u64.to_le_bytes());
        for v in [0.1f32, 0.2f32, 0.3f32] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        // 6. tokenizer.chat_template (string)
        let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
        push_str(&mut buf, "tokenizer.chat_template");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, template);

        let path = write_temp_file("valid_v3", &buf);
        let meta = read_gguf_metadata(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(meta.architecture.as_deref(), Some("qwen2"));
        assert_eq!(meta.chat_template.as_deref(), Some(template));
    }

    #[test]
    fn test_read_gguf_metadata_rejects_corrupt_and_non_gguf() {
        let bad_magic = write_temp_file("bad_magic", b"NOPE\x03\x00\x00\x00");
        assert!(read_gguf_metadata(&bad_magic).is_err());
        let _ = fs::remove_file(&bad_magic);

        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(b"GGUF");
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        let bad_ver_path = write_temp_file("bad_ver", &bad_ver);
        assert!(read_gguf_metadata(&bad_ver_path).is_err());
        let _ = fs::remove_file(&bad_ver_path);

        let mut truncated = Vec::new();
        truncated.extend_from_slice(b"GGUF");
        truncated.extend_from_slice(&3u32.to_le_bytes());
        truncated.extend_from_slice(&0u64.to_le_bytes());
        truncated.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut truncated, "general.architecture");
        truncated.extend_from_slice(&8u32.to_le_bytes());
        truncated.extend_from_slice(&50u64.to_le_bytes()); // claims 50 bytes, EOF
        let trunc_path = write_temp_file("truncated", &truncated);
        assert!(read_gguf_metadata(&trunc_path).is_err());
        let _ = fs::remove_file(&trunc_path);
    }
}
