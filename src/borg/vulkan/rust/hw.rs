// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! The Borg device (`BORGVK_HW`, `dev`): whether passes and dispatches run on it.

pub(crate) fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

/// Whether passes render on the device.
pub fn enabled() -> bool {
    env_set("BORGVK_HW")
}

/// Whether the simulator or the device can render a pass of this size.
pub fn serves_extent(w: u32, h: u32, has_depth_stencil: bool) -> bool {
    if !env_set("BORGVK_SIM_DIRECT") && !enabled() {
        return false;
    }
    // Depth and stencil take memory by area: a wide, low pass fits.
    (1..=4096).contains(&w) && (1..=4096).contains(&h) && (!has_depth_stencil || w * h <= 1 << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serves_needs_a_backend() {
        std::env::remove_var("BORGVK_SIM_DIRECT");
        std::env::remove_var("BORGVK_HW");
        assert!(!serves_extent(64, 64, false));
    }
}
