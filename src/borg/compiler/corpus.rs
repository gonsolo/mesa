// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Records each shader's result in BORGC_CORPUS_DIR, for A/B runs over a corpus.

pub fn key(nir_text: &str, vfetch: u32) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in nir_text.bytes().chain(vfetch.to_le_bytes()) {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

pub fn record(key: u64, ret: u32, blob: &[u8]) {
    let Some(dir) = &crate::config::env().corpus_dir else {
        return;
    };
    let mut out = ret.to_le_bytes().to_vec();
    out.extend_from_slice(blob);
    let _ = std::fs::write(format!("{dir}/{key:016x}.out"), out);
}

#[cfg(test)]
mod tests {
    use super::key;

    #[test]
    fn key_depends_on_text_and_flags() {
        assert_eq!(key("a", 1), key("a", 1));
        assert_ne!(key("a", 1), key("a", 2));
        assert_ne!(key("a", 1), key("b", 1));
    }
}
