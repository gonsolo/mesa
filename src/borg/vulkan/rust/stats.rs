// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Where a frame's time goes on the board (BORGVK_PERF or BORGVK_FRAMETIME): wall time, bytes and
//! link round trips per kind of work, the link's commands, and how the present was shown.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Kind {
    /// The driver's own work in a submit, not on the link; 0 is the host outside any span.
    Driver = 1,
    Up,
    /// Lists, registers and starts.
    Run,
    Wait,
    Fetch,
    Present,
    Perf,
}

const KINDS: [&str; 8] = [
    "host", "driver", "up", "run", "wait", "fetch", "present", "perf",
];
/// The link's commands, by their letter.
const CMDS: &[u8; 7] = b"WMFRPmD";

/// Per kind: microseconds, bytes sent, bytes received, round trips.
static BY_KIND: [[AtomicU64; 4]; 8] = [const { [const { AtomicU64::new(0) }; 4] }; 8];
static LINK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CMD: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub static JOBS: AtomicU64 = AtomicU64::new(0);
pub static WINDOWS: AtomicU64 = AtomicU64::new(0);

pub fn sent(b: &[u8]) {
    LINK[0].fetch_add(b.len() as u64, Relaxed);
    let word = |at: usize| {
        b.get(at..at + 4)
            .map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()))
    };
    let mut at = 0;
    while let Some(i) = b.get(at).and_then(|c| CMDS.iter().position(|x| x == c)) {
        CMD[i].fetch_add(1, Relaxed);
        at += match b[at] {
            b'W' => 5 + 8 * word(at + 1) as usize,
            b'M' => 9 + word(at + 5) as usize,
            b'F' | b'P' => 13,
            b'R' => 5,
            b'm' => 9,
            _ => 1,
        };
    }
}

pub fn received(n: usize, trip: bool) {
    LINK[1].fetch_add(n as u64, Relaxed);
    LINK[2].fetch_add(trip as u64, Relaxed);
}

pub fn on() -> bool {
    crate::hw::env_set("BORGVK_PERF") || crate::hw::env_set("BORGVK_FRAMETIME")
}

struct Mark {
    at: Instant,
    link: [u64; 3],
    stack: Vec<Kind>,
}

thread_local! {
    static MARK: RefCell<Mark> =
        RefCell::new(Mark { at: Instant::now(), link: [0; 3], stack: Vec::new() });
}

/// Credits what passed since the last mark to the innermost span, then moves the stack.
fn mark(f: impl FnOnce(&mut Vec<Kind>)) {
    MARK.with(|m| {
        let mut m = m.borrow_mut();
        let now = Instant::now();
        let link = LINK.each_ref().map(|c| c.load(Relaxed));
        if let Some(&k) = m.stack.last() {
            let c = &BY_KIND[k as usize];
            c[0].fetch_add((now - m.at).as_micros() as u64, Relaxed);
            (0..3).for_each(|i| {
                c[i + 1].fetch_add(link[i] - m.link[i], Relaxed);
            });
        }
        m.at = now;
        m.link = link;
        f(&mut m.stack);
    });
}

/// Time and link traffic until the drop go to `k`, minus the spans nested inside.
pub struct Span;

impl Span {
    pub fn new(k: Kind) -> Self {
        mark(|s| s.push(k));
        Span
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        mark(|s| {
            s.pop();
        });
    }
}

/// How the last present was shown: in place, or copied and why not in place.
pub static PRESENT: std::sync::Mutex<&str> = std::sync::Mutex::new("");

/// After a present: the frame's line, and the counters start again.
pub fn frame() {
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let now = Instant::now();
    let Some(t) = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now) else {
        BY_KIND
            .iter()
            .flatten()
            .chain(&CMD)
            .for_each(|c| c.store(0, Relaxed));
        [&JOBS, &WINDOWS].iter().for_each(|c| c.store(0, Relaxed));
        return;
    };
    let wall = (now - t).as_micros() as u64;
    let k: Vec<[u64; 4]> = BY_KIND
        .iter()
        .map(|c| c.each_ref().map(|v| v.swap(0, Relaxed)))
        .collect();
    let host = wall.saturating_sub(k.iter().map(|c| c[0]).sum());
    let mut line = format!("[frame] {} ms: host {}", wall / 1000, host / 1000);
    for (i, c) in k.iter().enumerate().skip(1) {
        line += &format!(", {} {}", KINDS[i], c[0] / 1000);
        if c[1] + c[2] > 0 {
            line += &format!(" ({}+{} KB, {} trips)", c[1] / 1024, c[2] / 1024, c[3]);
        }
    }
    let cmds: Vec<String> = CMD
        .iter()
        .zip(CMDS)
        .map(|(c, &l)| format!("{}{}", l as char, c.swap(0, Relaxed)))
        .collect();
    let present = *PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    eprintln!(
        "{line}; {} jobs {} windows; {}; present {present}",
        JOBS.swap(0, Relaxed),
        WINDOWS.swap(0, Relaxed),
        cmds.join(" ")
    );
}
