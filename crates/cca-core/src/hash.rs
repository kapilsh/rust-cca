//! Hash collections for the allocator's own keys (pointers, block ids,
//! streams). Every malloc and free hashes several of them, and none is chosen
//! by an adversary, so they use FxHash rather than the standard SipHash.

pub(crate) use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
