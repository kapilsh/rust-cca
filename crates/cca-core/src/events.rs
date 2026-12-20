//! Pooled CUDA events.
//!
//! Creating events concurrently from many threads can be very slow on some
//! drivers, so events are reused: a [`PooledEvent`] goes back to its
//! device's free list when dropped.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::backend::{Backend, EventHandle};
use crate::error::Result;
use crate::types::DeviceIndex;

pub(crate) struct EventPool {
    backend: Arc<dyn Backend>,
    per_device: Vec<Mutex<Vec<EventHandle>>>,
}

impl EventPool {
    pub fn new(backend: Arc<dyn Backend>, device_count: usize) -> Self {
        EventPool { backend, per_device: (0..device_count).map(|_| Mutex::new(Vec::new())).collect() }
    }

    pub fn get(self: &Arc<Self>, device: DeviceIndex) -> Result<PooledEvent> {
        let pool = &self.per_device[device as usize];
        let reused = pool.lock().pop();
        let handle = match reused {
            Some(h) => h,
            None => self.backend.event_create(device)?,
        };
        Ok(PooledEvent { handle, device, pool: self.clone() })
    }

    /// Number of idle events cached for `device`.
    pub fn idle(&self, device: DeviceIndex) -> usize {
        self.per_device[device as usize].lock().len()
    }

    pub fn empty_cache(&self) {
        for (device, pool) in self.per_device.iter().enumerate() {
            for e in pool.lock().drain(..) {
                self.backend.event_destroy(device as DeviceIndex, e);
            }
        }
    }
}

/// An event borrowed from an [`EventPool`].
pub(crate) struct PooledEvent {
    pub handle: EventHandle,
    device: DeviceIndex,
    pool: Arc<EventPool>,
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        self.pool.per_device[self.device as usize].lock().push(self.handle);
    }
}
