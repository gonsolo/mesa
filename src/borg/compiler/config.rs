// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The BORGC_* environment variables and the driver's option word (Flags).
use borgc_flags::*;
use std::sync::OnceLock;

/// The BORGC_* environment variables, read once per process.
pub struct Env {
    /// Progress messages (debug!).
    pub debug: bool,
    pub dump_nir: bool,
    pub dump_isa: bool,
    pub dump_alloc: bool,
    /// Writes each blob to <prefix>.vert.borg or .frag.borg.
    pub emit_blob: Option<String>,
    /// The first live-value limit tried before the built-in ones.
    /// Every fragment shader writes alpha.
    pub frag_alpha: bool,
    /// Records each compile's NIR hash and result for scripts/borgc_corpus.
    pub corpus_dir: Option<String>,
}

pub fn env() -> &'static Env {
    static ENV: OnceLock<Env> = OnceLock::new();
    ENV.get_or_init(|| {
        let set = |k| std::env::var(k).is_ok();
        Env {
            debug: set("BORGC_DEBUG"),
            dump_nir: set("BORGC_DUMP_NIR"),
            dump_isa: set("BORGC_DUMP_ISA"),
            dump_alloc: set("BORGC_DUMP_ALLOC"),
            emit_blob: std::env::var("BORGC_EMIT_BLOB").ok(),
            frag_alpha: set("BORGC_FRAG_ALPHA"),
            corpus_dir: std::env::var("BORGC_CORPUS_DIR").ok(),
        }
    })
}

#[derive(Clone, Copy)]
pub struct Flags(pub u32);

impl Flags {
    // Vertex stage.
    pub fn point_quads(self) -> bool {
        self.0 & BORGC_VS_POINT_QUADS != 0
    }
    pub fn pntc_varyings(self) -> bool {
        self.0 & BORGC_VS_PNTC_VARYINGS != 0
    }
    // Fragment stage.
    pub fn bytes_packed(self) -> bool {
        self.0 & BORGC_FS_BYTES_PACKED != 0
    }
    pub fn r8_unorm(self) -> bool {
        self.0 & BORGC_FS_R8_UNORM != 0
    }
    pub fn alpha_output(self) -> bool {
        self.0 & BORGC_FS_ALPHA_OUTPUT != 0
    }
    pub fn half(self) -> bool {
        self.0 & BORGC_FS_HALF != 0
    }
    pub fn dst_half(self) -> bool {
        !self.multi_target() && self.0 & BORGC_FS_DST_HALF4 != 0
    }
    pub fn packed(self) -> bool {
        self.0 & BORGC_FS_PACKED != 0
    }
    pub fn multi_target(self) -> bool {
        self.0 & BORGC_FS_MULTI_TARGET != 0
    }
    /// No packing epilogue: the target's word is stored as written (R32 formats).
    pub fn raw_word(self) -> bool {
        self.0
            & (BORGC_FS_BYTES_PACKED
                | BORGC_FS_R8_UNORM
                | BORGC_FS_ALPHA_OUTPUT
                | BORGC_FS_HALF
                | BORGC_FS_PACKED
                | BORGC_FS_DST_HALF4
                | BORGC_FS_MULTI_TARGET)
            == 0
    }
    pub fn target_count(self) -> usize {
        ((self.0 >> BORGC_FS_TARGETS_SHIFT) & 7) as usize + 1
    }
    pub fn target_unused(self) -> bool {
        self.0 & BORGC_FS_TARGET_UNUSED != 0
    }
    pub fn half_channels(self) -> usize {
        if self.0 & BORGC_FS_HALF1 != 0 {
            1
        } else if self.0 & BORGC_FS_HALF3 != 0 {
            3
        } else if self.0 & BORGC_FS_HALF4 != 0 || self.dst_half() {
            4
        } else {
            2
        }
    }
    /// A point pipeline's fragment shader: gl_PointCoord's varying, stored plus one.
    pub fn points(self) -> bool {
        self.0 >> BORGC_FS_PNTC_BASE_SHIFT != 0
    }
    pub fn pntc_base(self) -> u32 {
        (self.0 >> BORGC_FS_PNTC_BASE_SHIFT).wrapping_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::Flags;

    #[test]
    fn vertex_bits() {
        let f = Flags(0x4000_0005);
        assert!(f.point_quads() && !f.pntc_varyings());
        assert!(Flags(0x2000_0000).pntc_varyings());
    }

    #[test]
    fn fragment_bits() {
        assert!(Flags(1).bytes_packed() && Flags(2).r8_unorm() && Flags(4).alpha_output());
        assert!(Flags(8).half() && Flags(0x10).packed() && Flags(0x100).multi_target());
        assert!(!Flags(0).half() && !Flags(0).multi_target());
        assert!(Flags(0).raw_word() && Flags(7 << 24).raw_word());
        assert!(
            ![1, 2, 4, 8, 0x10, 0x100, 0x8000]
                .iter()
                .any(|&w| Flags(w).raw_word())
        );
    }

    #[test]
    fn half_channels() {
        let n = |w| Flags(w).half_channels();
        assert_eq!((n(0), n(0x20), n(0x40), n(0x80)), (2, 1, 3, 4));
    }

    #[test]
    fn targets() {
        let f = Flags(0x100 | 2 << 9);
        assert!(f.multi_target() && !f.dst_half());
        assert_eq!(f.target_count(), 3);
    }

    #[test]
    fn pntc_base_is_the_top_byte() {
        assert_eq!(Flags(7 << 24 | 0x2000_0000).pntc_base(), 0x26);
    }
}
