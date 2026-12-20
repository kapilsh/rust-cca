//! Diagnostics the C++ allocator writes with `LOG(INFO/WARNING/ERROR)`.
//!
//! Messages go to one process-wide sink, which an embedder replaces to route
//! them into its own logging (PyTorch: c10 logging, so `TORCH_CPP_LOG_LEVEL`
//! applies). Without one, warnings and errors go to stderr and info is
//! dropped.

use std::sync::{Arc, RwLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Info,
    Warning,
    Error,
}

pub type Sink = Arc<dyn Fn(Level, &str) + Send + Sync>;

static SINK: RwLock<Option<Sink>> = RwLock::new(None);

/// Replaces the sink; `None` restores the default.
pub fn set_sink(sink: Option<Sink>) {
    *SINK.write().unwrap_or_else(|e| e.into_inner()) = sink;
}

pub fn log(level: Level, message: &str) {
    let sink = SINK.read().unwrap_or_else(|e| e.into_inner()).clone();
    match sink {
        Some(sink) => sink(level, message),
        None if level >= Level::Warning => eprintln!("{message}"),
        None => {}
    }
}

pub fn info(message: &str) {
    log(Level::Info, message)
}

pub fn warning(message: &str) {
    log(Level::Warning, message)
}

pub fn error(message: &str) {
    log(Level::Error, message)
}
