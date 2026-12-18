//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
    // Finer split of the former composite `SmallSend` stage.
    /// `Host::heap_send`: fed graphics-heap uploads.
    HeapSend,
    /// Final `CopyBatch::flush` (including any early flush).
    CopyFlush,
    /// `signal_copies`, sparse tile sends and alias-pool sends before `CardBefore`.
    CopySignal,
    // Finer split of heap_send.
    HeapTake,
    HeapCoalesce,
    HeapWriters,
    HeapCallback,
    HeapRecord,
    HeapRetire,
    /// `queue::present`: waiting for submit-ahead to drain queued submissions.
    PresentDrain,
    /// `queue::present` after the drain: swap-chain present and its waits.
    PresentHost,
}

/// Diagnostic wall-time attribution (`LARP_CPU_PHASE_TIMES=1`, off by default).
/// It partitions the leaf stages already marked below, independently of Tracy,
/// so an ordinary release build gives a per-stage ms/frame account.
const PHASES: usize = Place::PresentHost as usize + 1;
const PHASE_NAMES: [&str; PHASES] = [
    "lock", "plan", "blocked", "sweep", "begin", "ask_once", "steps", "preludes", "flush",
    "snapshots", "pieces_send", "texture_send", "small_send", "card_before", "execute", "after",
    "sync", "queue_call", "join_line", "most_wait", "land", "release", "present", "signal",
    "wait", "frame_wait", "heap_send", "copy_flush", "copy_signal", "heap_take", "heap_coalesce",
    "heap_writers", "heap_callback", "heap_record", "heap_retire", "present_drain", "present_host",
];
static PHASE_NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static PHASE_CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

fn phase_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_CPU_PHASE_TIMES").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"))
    })
}

#[derive(Clone, Copy)]
struct Running {
    place: Place,
    since: Instant,
}

fn credit(running: Running) {
    let ns = running.since.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    PHASE_NS[running.place as usize].fetch_add(ns, Ordering::Relaxed);
}

fn start_place(place: Place) -> Running {
    PHASE_CALLS[place as usize].fetch_add(1, Ordering::Relaxed);
    Running { place, since: Instant::now() }
}

thread_local! {
    /// The innermost running stage on this thread when `LARP_CPU_PHASE_TIMES` is on.
    static PHASE_RUNNING: RefCell<Option<Running>> = const { RefCell::new(None) };
}

fn phase_enter(place: Place) -> Option<Running> {
    if !phase_enabled() {
        return None;
    }
    let previous = PHASE_RUNNING.with(|cell| cell.borrow_mut().replace(start_place(place)));
    // A nested place takes over the clock: credit the stage it interrupted up to
    // now and resume that stage fresh when the nested place drops.
    previous.inspect(|&running| credit(running));
    previous
}

fn phase_to(place: Place) {
    if !phase_enabled() {
        return;
    }
    let previous = PHASE_RUNNING.with(|cell| cell.borrow_mut().replace(start_place(place)));
    previous.inspect(|&running| credit(running));
}

fn phase_leave(previous: Option<Running>) {
    if !phase_enabled() {
        return;
    }
    PHASE_RUNNING.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(running) = slot.take() {
            credit(running);
        }
        if let Some(mut resumed) = previous {
            resumed.since = Instant::now();
            *slot = Some(resumed);
        }
    });
}

/// Logs and resets the per-stage wall-time account. Called with the 5 s frame line.
pub(crate) fn line(frames: f64) {
    if !phase_enabled() || frames <= 0.0 {
        return;
    }
    let mut text = String::new();
    for i in 0..PHASES {
        let ns = PHASE_NS[i].swap(0, Ordering::Relaxed);
        let calls = PHASE_CALLS[i].swap(0, Ordering::Relaxed);
        if ns != 0 || calls != 0 {
            let _ = write!(text, " {}={:.3}ms/{:.1}", PHASE_NAMES[i], ns as f64 / 1e6 / frames, calls as f64 / frames);
        }
    }
    tracing::info!(frames, "CPU phase wall time (LARP_CPU_PHASE_TIMES, exclusive ms/frame / calls/frame, all threads):{text}");
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
        Place::HeapSend => at!("submit: heap_send"),
        Place::CopyFlush => at!("submit: final copy flush"),
        Place::CopySignal => at!("submit: copy signals and tile sends"),
        Place::HeapTake => at!("heap: take shard queues"),
        Place::HeapCoalesce => at!("heap: coalesce and assemble staging"),
        Place::HeapWriters => at!("heap: writers done"),
        Place::HeapCallback => at!("heap: build copy entries"),
        Place::HeapRecord => at!("heap: CopyBatch record"),
        Place::HeapRetire => at!("heap: retire tail"),
        Place::PresentDrain => at!("present: drain submit-ahead"),
        Place::PresentHost => at!("present: host present"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    previous: Option<Running>,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let previous = phase_enter(place);
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, previous };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, previous }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let previous = phase_enter(Place::Lock);
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, previous };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, previous }
}

impl Drop for Opened {
    fn drop(&mut self) {
        phase_leave(self.previous.take());
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    phase_to(place);
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}
