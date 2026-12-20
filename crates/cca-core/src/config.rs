//! Allocator settings.
//!
//! The allocator reads every setting through [`ConfigSource`] at the moment
//! it needs it, as the C++ allocator reads its config singletons: settings
//! can change at runtime (`torch.cuda.memory._set_allocator_settings`).
//!
//! [`AllocatorConfig`] is a self-contained implementation that parses the
//! `PYTORCH_CUDA_ALLOC_CONF` format. An embedder that owns its own settings
//! (PyTorch) implements [`ConfigSource`] by forwarding to them instead.

use parking_lot::RwLock;

use crate::constants::*;
use crate::error::{AllocError, Result};
use crate::types::StreamHandle;

/// Read access to the settings the device allocator consults.
pub trait ConfigSource: Send + Sync {
    fn max_split_size(&self) -> usize;
    fn max_non_split_rounding_size(&self) -> usize;
    /// Divisions for the power-of-two interval `size` falls in; 0 or 1
    /// disables rounding for that interval.
    fn roundup_power2_divisions(&self, size: usize) -> usize;
    fn garbage_collection_threshold(&self) -> f64;
    fn large_segment_size(&self) -> usize;
    fn expandable_segments(&self) -> bool;
    fn release_lock_on_cudamalloc(&self) -> bool;
    fn graph_capture_record_stream_reuse(&self) -> bool;
    fn throw_on_cudamalloc_oom(&self) -> bool;
    fn per_process_memory_fraction(&self) -> f64;
    /// Virtual address space to reserve for a new growable expandable
    /// segment on `stream`, given the default `full_reserve` (9/8 of device
    /// memory). The default keeps the full reserve.
    fn expandable_segment_reserve(
        &self,
        _stream: Option<StreamHandle>,
        _total_memory: usize,
        full_reserve: usize,
    ) -> usize {
        full_reserve
    }
    /// Name of the reserve class of `stream`
    /// (`getExpandableSegmentReserveClassForStream`), empty if none. Only
    /// used in error messages.
    fn expandable_segment_reserve_class(&self, _stream: StreamHandle) -> String {
        String::new()
    }
}

/// Plain values of every setting. Defaults match PyTorch.
#[derive(Clone, Debug, PartialEq)]
pub struct AllocatorSettings {
    pub max_split_size: usize,
    pub max_non_split_rounding_size: usize,
    pub roundup_power2_divisions: [usize; ROUNDUP_POWER2_INTERVALS],
    pub garbage_collection_threshold: f64,
    pub large_segment_size: usize,
    pub expandable_segments: bool,
    pub release_lock_on_cudamalloc: bool,
    pub graph_capture_record_stream_reuse: bool,
    pub throw_on_cudamalloc_oom: bool,
    pub per_process_memory_fraction: f64,
    /// Reserve for growable expandable segments as a fraction of device
    /// memory (`expandable_segments_reserve`), if set.
    pub expandable_segments_reserve_fraction: Option<f64>,
    pub last_allocator_settings: String,
}

impl Default for AllocatorSettings {
    fn default() -> Self {
        Self {
            max_split_size: usize::MAX,
            max_non_split_rounding_size: DEFAULT_LARGE_SEGMENT_SIZE,
            roundup_power2_divisions: [0; ROUNDUP_POWER2_INTERVALS],
            garbage_collection_threshold: 0.0,
            large_segment_size: DEFAULT_LARGE_SEGMENT_SIZE,
            expandable_segments: false,
            release_lock_on_cudamalloc: false,
            graph_capture_record_stream_reuse: false,
            throw_on_cudamalloc_oom: false,
            per_process_memory_fraction: 1.0,
            expandable_segments_reserve_fraction: None,
            last_allocator_settings: String::new(),
        }
    }
}

/// Index of the `roundup_power2_divisions` interval for `size`: 0 for
/// sizes up to 2 MiB, then one per power of two, capped at the last one.
pub fn roundup_interval_index(size: usize) -> usize {
    let log_size = (usize::BITS - size.leading_zeros()).saturating_sub(1) as usize;
    let interval_start = MB.trailing_zeros() as usize;
    let index = log_size.saturating_sub(interval_start);
    index.min(ROUNDUP_POWER2_INTERVALS - 1)
}

/// Thread-safe, runtime-updatable settings parsed from the
/// `PYTORCH_CUDA_ALLOC_CONF` format.
#[derive(Debug, Default)]
pub struct AllocatorConfig {
    settings: RwLock<AllocatorSettings>,
}

impl AllocatorConfig {
    pub fn new(settings: AllocatorSettings) -> Self {
        Self { settings: RwLock::new(settings) }
    }

    /// Settings from `PYTORCH_CUDA_ALLOC_CONF`, else `PYTORCH_ALLOC_CONF`,
    /// else the defaults.
    pub fn from_env() -> Result<Self> {
        let config = Self::default();
        for var in ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"] {
            if let Ok(value) = std::env::var(var) {
                config.parse(&value)?;
                break;
            }
        }
        Ok(config)
    }

    pub fn snapshot(&self) -> AllocatorSettings {
        self.settings.read().clone()
    }

    pub fn update(&self, f: impl FnOnce(&mut AllocatorSettings)) {
        f(&mut self.settings.write());
    }

    /// Applies a settings string such as
    /// `"expandable_segments:True,max_split_size_mb:64"`.
    ///
    /// As in PyTorch, `max_split_size_mb`, `roundup_power2_divisions` and
    /// `garbage_collection_threshold` reset to their defaults on every call;
    /// the other options keep their value unless given. Nothing changes if
    /// the string is invalid.
    pub fn parse(&self, env: &str) -> Result<()> {
        let entries = parse_entries(env)?;
        let mut s = self.settings.read().clone();
        s.max_split_size = usize::MAX;
        s.roundup_power2_divisions = [0; ROUNDUP_POWER2_INTERVALS];
        s.garbage_collection_threshold = 0.0;
        s.last_allocator_settings = env.to_string();

        // large_segment_size_mb first: the split limits are checked against it.
        for e in entries.iter().filter(|e| e.key == "large_segment_size_mb") {
            let bytes = e.size_mb()?;
            if bytes <= MIN_LARGE_ALLOC {
                return Err(value_error(format!(
                    "Allocator option 'large_segment_size_mb' must be > {}",
                    MIN_LARGE_ALLOC / MB
                )));
            }
            s.large_segment_size = bytes;
        }
        s.max_non_split_rounding_size = s.large_segment_size;
        let large_mb = s.large_segment_size / MB;

        for e in &entries {
            match e.key.as_str() {
                "large_segment_size_mb" => {}
                "max_split_size_mb" | "max_non_split_rounding_mb" => {
                    let mb = e.unsigned()?;
                    if mb < large_mb as u64 {
                        return Err(value_error(format!(
                            "Allocator option '{}' must be >= large_segment_size_mb ({large_mb})",
                            e.key
                        )));
                    }
                    let bytes = mb.min((usize::MAX / MB) as u64) as usize * MB;
                    if e.key == "max_split_size_mb" {
                        s.max_split_size = bytes;
                    } else {
                        s.max_non_split_rounding_size = bytes;
                    }
                }
                "garbage_collection_threshold" => {
                    let t = e.double()?;
                    if !(0.0..1.0).contains(&t) {
                        return Err(value_error(
                            "Allocator option 'garbage_collection_threshold' must be in [0, 1), where 0 disables it",
                        ));
                    }
                    s.garbage_collection_threshold = t;
                }
                "roundup_power2_divisions" => {
                    s.roundup_power2_divisions = e.roundup_divisions(s.roundup_power2_divisions)?;
                }
                "expandable_segments" => s.expandable_segments = e.boolean()?,
                "release_lock_on_cudamalloc" | "release_lock_on_hipmalloc" => {
                    s.release_lock_on_cudamalloc = e.boolean()?
                }
                "graph_capture_record_stream_reuse" => s.graph_capture_record_stream_reuse = e.boolean()?,
                "throw_on_cudamalloc_oom" => s.throw_on_cudamalloc_oom = e.boolean()?,
                "per_process_memory_fraction" => {
                    let f = e.double()?;
                    if !(0.0..=1.0).contains(&f) {
                        return Err(value_error("Allocator option 'per_process_memory_fraction' must be in [0, 1]"));
                    }
                    s.per_process_memory_fraction = f;
                }
                "expandable_segments_reserve" => {
                    let f = e.double()?;
                    s.expandable_segments_reserve_fraction = (f.is_finite() && f > 0.0).then_some(f);
                }
                // Host-allocator and backend options do not affect the device
                // allocator.
                k if k.starts_with("pinned_") || k == "backend" => {}
                "expandable_segments_reserve_by_class" => {}
                other => return Err(value_error(format!("Unrecognized key '{other}' in CUDA allocator config."))),
            }
        }
        *self.settings.write() = s;
        Ok(())
    }
}

impl ConfigSource for AllocatorConfig {
    fn max_split_size(&self) -> usize {
        self.settings.read().max_split_size
    }
    fn max_non_split_rounding_size(&self) -> usize {
        self.settings.read().max_non_split_rounding_size
    }
    fn roundup_power2_divisions(&self, size: usize) -> usize {
        self.settings.read().roundup_power2_divisions[roundup_interval_index(size)]
    }
    fn garbage_collection_threshold(&self) -> f64 {
        self.settings.read().garbage_collection_threshold
    }
    fn large_segment_size(&self) -> usize {
        self.settings.read().large_segment_size
    }
    fn expandable_segments(&self) -> bool {
        self.settings.read().expandable_segments
    }
    fn release_lock_on_cudamalloc(&self) -> bool {
        self.settings.read().release_lock_on_cudamalloc
    }
    fn graph_capture_record_stream_reuse(&self) -> bool {
        self.settings.read().graph_capture_record_stream_reuse
    }
    fn throw_on_cudamalloc_oom(&self) -> bool {
        self.settings.read().throw_on_cudamalloc_oom
    }
    fn per_process_memory_fraction(&self) -> f64 {
        self.settings.read().per_process_memory_fraction
    }
    fn expandable_segment_reserve(
        &self,
        _stream: Option<StreamHandle>,
        total_memory: usize,
        full_reserve: usize,
    ) -> usize {
        match self.settings.read().expandable_segments_reserve_fraction {
            Some(f) => ((f * total_memory as f64) as usize).min(full_reserve),
            None => full_reserve,
        }
    }
}

fn value_error(msg: impl Into<String>) -> AllocError {
    AllocError::InvalidArgument(msg.into())
}

/// One `key:value` or `key:[item, boundary:value, ...]` entry.
#[derive(Debug, Clone, PartialEq)]
struct ConfigEntry {
    key: String,
    value: String,
    items: Option<Vec<(String, String)>>,
}

impl ConfigEntry {
    fn unsigned(&self) -> Result<u64> {
        self.value.parse::<u64>().map_err(|_| {
            value_error(format!("Allocator option '{}' expects a non-negative integer, got '{}'", self.key, self.value))
        })
    }

    fn size_mb(&self) -> Result<usize> {
        Ok(self.unsigned()?.min((usize::MAX / MB) as u64) as usize * MB)
    }

    fn double(&self) -> Result<f64> {
        self.value
            .parse::<f64>()
            .map_err(|_| value_error(format!("Allocator option '{}' expects a number, got '{}'", self.key, self.value)))
    }

    fn boolean(&self) -> Result<bool> {
        match self.value.as_str() {
            "True" => Ok(true),
            "False" => Ok(false),
            v => Err(value_error(format!(
                "Expected 'True' or 'False' for allocator option '{}' but got '{v}'",
                self.key
            ))),
        }
    }

    fn roundup_divisions(
        &self,
        mut out: [usize; ROUNDUP_POWER2_INTERVALS],
    ) -> Result<[usize; ROUNDUP_POWER2_INTERVALS]> {
        let check_divisions = |d: u64| -> Result<usize> {
            if d == 0 || d.is_power_of_two() {
                Ok(d as usize)
            } else {
                Err(value_error("For roundups, the divisions has to be power of 2 or 0 to disable roundup "))
            }
        };
        let Some(items) = &self.items else {
            out.fill(check_divisions(self.unsigned()?)?);
            return Ok(out);
        };
        let mut last_index = 0usize;
        let mut first_value = true;
        for (boundary, value) in items {
            if value.is_empty() {
                return Err(value_error(format!(
                    "For roundups, expected <boundary>:<divisions> list items but got '{boundary}'"
                )));
            }
            let divisions = check_divisions(
                value.parse::<u64>().map_err(|_| value_error(format!("invalid roundup divisions '{value}'")))?,
            )?;
            if boundary == ">" {
                out[last_index + 1..].fill(divisions);
                continue;
            }
            let b =
                boundary.parse::<u64>().map_err(|_| value_error(format!("invalid roundup boundary '{boundary}'")))?;
            if !b.is_power_of_two() {
                return Err(value_error("For roundups, the intervals have to be power of 2 "));
            }
            let index = ((63 - b.leading_zeros()) as usize).min(ROUNDUP_POWER2_INTERVALS - 1);
            if first_value {
                out[..index].fill(divisions);
                first_value = false;
            }
            out[index] = divisions;
            last_index = index;
        }
        Ok(out)
    }
}

fn tokenize(env: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut buffer = String::new();
    for ch in env.chars() {
        if matches!(ch, ',' | ':' | '[' | ']') {
            if !buffer.is_empty() {
                tokens.push(std::mem::take(&mut buffer));
            }
            tokens.push(ch.to_string());
        } else if !ch.is_whitespace() {
            buffer.push(ch);
        }
    }
    if !buffer.is_empty() {
        tokens.push(buffer);
    }
    tokens
}

fn parse_entries(env: &str) -> Result<Vec<ConfigEntry>> {
    let t = tokenize(env);
    let is_sep = |i: usize| matches!(t[i].as_str(), "," | ":" | "[" | "]");
    let mut entries = Vec::new();
    let mut i = 0;
    while i < t.len() {
        let key = t[i].clone();
        i += 2;
        if i >= t.len() || (t[i] != "[" && is_sep(i)) || t[i - 1] != ":" {
            return Err(value_error(format!("Expected a value for allocator option '{key}'")));
        }
        let mut entry = ConfigEntry { key, value: String::new(), items: None };
        if t[i] != "[" {
            entry.value = t[i].clone();
        } else {
            let mut items = Vec::new();
            i += 1;
            while i < t.len() && t[i] != "]" {
                if is_sep(i) {
                    return Err(value_error(format!(
                        "Expected a list item for allocator option '{}' but got '{}'",
                        entry.key, t[i]
                    )));
                }
                let mut item = (t[i].clone(), String::new());
                if i + 2 < t.len() && t[i + 1] == ":" && !is_sep(i + 2) {
                    item.1 = t[i + 2].clone();
                    i += 2;
                }
                items.push(item);
                if i + 1 < t.len() && t[i + 1] == "," {
                    i += 1;
                }
                i += 1;
            }
            if i >= t.len() {
                return Err(value_error(format!(
                    "Expected ']' to close the list for allocator option '{}'",
                    entry.key
                )));
            }
            entry.items = Some(items);
        }
        entries.push(entry);
        i += 1; // past the value (or ']')
        if i < t.len() {
            i += 1; // ','
        }
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_pytorch() {
        let c = AllocatorConfig::default();
        assert_eq!(c.max_split_size(), usize::MAX);
        assert_eq!(c.large_segment_size(), 20 * MB);
        assert_eq!(c.max_non_split_rounding_size(), 20 * MB);
        assert!(!c.expandable_segments());
        assert_eq!(c.per_process_memory_fraction(), 1.0);
        assert_eq!(c.roundup_power2_divisions(123), 0);
    }

    #[test]
    fn parses_scalars() {
        let c = AllocatorConfig::default();
        c.parse(
            "max_split_size_mb:64, expandable_segments:True,garbage_collection_threshold:0.6,\
             release_lock_on_cudamalloc:True,throw_on_cudamalloc_oom:True,per_process_memory_fraction:0.5",
        )
        .unwrap();
        assert_eq!(c.max_split_size(), 64 * MB);
        assert!(c.expandable_segments());
        assert_eq!(c.garbage_collection_threshold(), 0.6);
        assert!(c.release_lock_on_cudamalloc());
        assert!(c.throw_on_cudamalloc_oom());
        assert_eq!(c.per_process_memory_fraction(), 0.5);
    }

    #[test]
    fn some_options_reset_on_every_parse() {
        let c = AllocatorConfig::default();
        c.parse("max_split_size_mb:64,expandable_segments:True").unwrap();
        c.parse("garbage_collection_threshold:0.5").unwrap();
        assert_eq!(c.max_split_size(), usize::MAX);
        assert!(c.expandable_segments(), "expandable_segments persists");
    }

    #[test]
    fn roundup_scalar_and_list() {
        let c = AllocatorConfig::default();
        c.parse("roundup_power2_divisions:4").unwrap();
        assert!(c.snapshot().roundup_power2_divisions.iter().all(|&d| d == 4));

        c.parse("roundup_power2_divisions:[256:1,512:2,1024:4,>:8]").unwrap();
        let d = c.snapshot().roundup_power2_divisions;
        // 256 MiB -> index 8, 512 -> 9, 1024 -> 10.
        assert_eq!(&d[..8], &[1; 8]);
        assert_eq!(d[8], 1);
        assert_eq!(d[9], 2);
        assert_eq!(d[10], 4);
        assert_eq!(&d[11..], &[8; 5]);
    }

    #[test]
    fn rejects_bad_values() {
        let c = AllocatorConfig::default();
        assert!(c.parse("roundup_power2_divisions:3").is_err());
        assert!(c.parse("garbage_collection_threshold:1.0").is_err());
        assert!(c.parse("max_split_size_mb:2").is_err(), "below large_segment_size_mb");
        assert!(c.parse("expandable_segments:yes").is_err());
        assert!(c.parse("bogus_key:1").is_err());
        assert!(c.parse("large_segment_size_mb:5").is_err());
        assert!(c.parse("max_split_size_mb").is_err());
    }

    #[test]
    fn large_segment_size_raises_rounding_limit() {
        let c = AllocatorConfig::default();
        c.parse("large_segment_size_mb:40,max_split_size_mb:40").unwrap();
        assert_eq!(c.large_segment_size(), 40 * MB);
        assert_eq!(c.max_non_split_rounding_size(), 40 * MB);
        assert_eq!(c.max_split_size(), 40 * MB);
    }

    #[test]
    fn interval_index() {
        assert_eq!(roundup_interval_index(1), 0);
        assert_eq!(roundup_interval_index(MB), 0);
        assert_eq!(roundup_interval_index(2 * MB), 1);
        assert_eq!(roundup_interval_index(3 * MB), 1);
        assert_eq!(roundup_interval_index(256 * MB), 8);
        assert_eq!(roundup_interval_index(usize::MAX), 15);
    }

    #[test]
    fn host_options_ignored() {
        let c = AllocatorConfig::default();
        c.parse("pinned_use_cuda_host_register:True,pinned_num_register_threads:8,backend:native").unwrap();
    }
}
