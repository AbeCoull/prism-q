//! Typed device allocation wrapper with host-to-device and device-to-host copies.

#[cfg(feature = "parallel")]
use cudarc::driver::{CudaEvent, CudaStream, PinnedHostSlice};
use cudarc::driver::{CudaSlice, DevicePtr, DeviceRepr, ValidAsZeroBits, sys};

use crate::error::Result;

use super::device::GpuDevice;
use super::{alloc_driver_err, driver_err};

/// RAII wrapper over a typed device allocation.
pub struct GpuBuffer<T: DeviceRepr> {
    slice: CudaSlice<T>,
}

impl<T: DeviceRepr + ValidAsZeroBits> GpuBuffer<T> {
    /// Allocate `len` elements of `T` on the given device, zero-initialised.
    pub fn alloc_zeros(device: &GpuDevice, len: usize) -> Result<Self> {
        let stream = device.stream()?;
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        let slice = stream
            .alloc_zeros::<T>(len)
            .map_err(|e| alloc_driver_err(Some(device), "alloc_zeros", bytes, e))?;
        Ok(Self { slice })
    }

    /// Zero all elements in place on the device stream.
    pub(crate) fn zero(&mut self, device: &GpuDevice) -> Result<()> {
        let stream = device.stream()?;
        stream
            .memset_zeros(&mut self.slice)
            .map_err(|e| driver_err("memset_zeros", e))
    }

    /// Zero the first `len` elements in place on the device stream.
    pub(crate) fn zero_prefix(&mut self, device: &GpuDevice, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        assert!(len <= self.slice.len());
        let stream = device.stream()?;
        let mut view = self.slice.slice_mut(0..len);
        stream
            .memset_zeros(&mut view)
            .map_err(|e| driver_err("memset_zeros", e))
    }
}

impl<T: DeviceRepr> GpuBuffer<T> {
    /// Allocate a device buffer initialized from `host` in one transfer,
    /// skipping the zero fill of [`alloc_zeros`](Self::alloc_zeros).
    pub fn from_host(device: &GpuDevice, host: &[T]) -> Result<Self> {
        let stream = device.stream()?;
        let bytes = host.len().saturating_mul(std::mem::size_of::<T>());
        let slice = stream
            .clone_htod(host)
            .map_err(|e| alloc_driver_err(Some(device), "from_host", bytes, e))?;
        device.count_upload();
        Ok(Self { slice })
    }

    /// Copy `host.len()` elements from host to device (in-place).
    pub fn copy_from_host(&mut self, device: &GpuDevice, host: &[T]) -> Result<()> {
        let stream = device.stream()?;
        stream
            .memcpy_htod(host, &mut self.slice)
            .map_err(|e| driver_err("copy_from_host", e))?;
        device.count_upload();
        Ok(())
    }

    /// Copy `host` into the first `host.len()` elements of this buffer.
    pub(crate) fn copy_prefix_from_host(&mut self, device: &GpuDevice, host: &[T]) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        assert!(host.len() <= self.slice.len());
        let stream = device.stream()?;
        let mut view = self.slice.slice_mut(0..host.len());
        stream
            .memcpy_htod(host, &mut view)
            .map_err(|e| driver_err("copy_prefix_from_host", e))?;
        device.count_upload();
        Ok(())
    }

    /// Copy all of `src` into the start of this buffer on the device.
    pub(crate) fn copy_from_device(
        &mut self,
        device: &GpuDevice,
        src: &GpuBuffer<T>,
    ) -> Result<()> {
        let stream = device.stream()?;
        stream
            .memcpy_dtod(&src.slice, &mut self.slice)
            .map_err(|e| driver_err("copy_from_device", e))
    }

    /// Copy the first `len` elements of `src` into the start of this buffer on the device.
    pub(crate) fn copy_prefix_from_device(
        &mut self,
        device: &GpuDevice,
        src: &GpuBuffer<T>,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        assert!(len <= src.slice.len() && len <= self.slice.len());
        let stream = device.stream()?;
        let src_view = src.slice.slice(0..len);
        let mut dst_view = self.slice.slice_mut(0..len);
        stream
            .memcpy_dtod(&src_view, &mut dst_view)
            .map_err(|e| driver_err("copy_prefix_from_device", e))
    }

    /// Copy the first `host.len()` elements from the device into `host`.
    pub(crate) fn copy_prefix_to_host(&self, device: &GpuDevice, host: &mut [T]) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        assert!(host.len() <= self.slice.len());
        let stream = device.stream()?;
        let src_view = self.slice.slice(0..host.len());
        stream
            .memcpy_dtoh(&src_view, host)
            .map_err(|e| driver_err("copy_prefix_to_host", e))?;
        device.count_drain();
        Ok(())
    }

    /// Copy `host.len()` elements starting at `offset` from the device into `host`.
    #[cfg(feature = "distributed")]
    pub(crate) fn copy_range_to_host(
        &self,
        device: &GpuDevice,
        offset: usize,
        host: &mut [T],
    ) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        assert!(offset + host.len() <= self.slice.len());
        let stream = device.stream()?;
        let src_view = self.slice.slice(offset..offset + host.len());
        stream
            .memcpy_dtoh(&src_view, host)
            .map_err(|e| driver_err("copy_range_to_host", e))?;
        device.count_drain();
        Ok(())
    }

    /// Copy `host` into this buffer starting at `offset`.
    #[cfg(feature = "distributed")]
    pub(crate) fn copy_range_from_host(
        &mut self,
        device: &GpuDevice,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        assert!(offset + host.len() <= self.slice.len());
        let stream = device.stream()?;
        let mut dst_view = self.slice.slice_mut(offset..offset + host.len());
        stream
            .memcpy_htod(host, &mut dst_view)
            .map_err(|e| driver_err("copy_range_from_host", e))?;
        device.count_upload();
        Ok(())
    }

    /// Copy `len` elements from `src[src_offset..]` into `self[dst_offset..]` on the device.
    #[cfg(feature = "distributed")]
    pub(crate) fn copy_range_from_device(
        &mut self,
        device: &GpuDevice,
        dst_offset: usize,
        src: &GpuBuffer<T>,
        src_offset: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        assert!(src_offset + len <= src.slice.len() && dst_offset + len <= self.slice.len());
        let stream = device.stream()?;
        let src_view = src.slice.slice(src_offset..src_offset + len);
        let mut dst_view = self.slice.slice_mut(dst_offset..dst_offset + len);
        stream
            .memcpy_dtod(&src_view, &mut dst_view)
            .map_err(|e| driver_err("copy_range_from_device", e))
    }

    /// Synchronize the device stream and return the raw device address of element `offset`.
    #[cfg(feature = "distributed")]
    pub(crate) fn sync_device_ptr_at(&self, device: &GpuDevice, offset: usize) -> Result<u64> {
        assert!(offset <= self.slice.len());
        let stream = device.stream()?;
        stream
            .synchronize()
            .map_err(|e| driver_err("synchronize", e))?;
        let (base, _sync) = self.slice.device_ptr(stream);
        Ok(base + (offset * std::mem::size_of::<T>()) as u64)
    }

    /// Copy the whole buffer from the device into the start of `host`, leaving the rest
    /// of `host` untouched. With `parallel`, copies of `STAGED_READBACK_MIN_BYTES` or more
    /// check out `HostStaging` and fall back to a direct copy when another readback holds
    /// the slots; a failed pinned allocation of its slots returns the error.
    pub fn copy_to_host(&self, device: &GpuDevice, host: &mut [T]) -> Result<()> {
        #[cfg(feature = "parallel")]
        if self.slice.num_bytes() >= STAGED_READBACK_MIN_BYTES
            && let Some(mut staging) = device.checkout_staging()?
        {
            staging.copy_to_host(&self.slice, host)?;
            device.count_drain();
            return Ok(());
        }
        let stream = device.stream()?;
        stream
            .memcpy_dtoh(&self.slice, &mut host[..self.slice.len()])
            .map_err(|e| driver_err("copy_to_host", e))?;
        device.count_drain();
        Ok(())
    }
}

impl<T: DeviceRepr> GpuBuffer<T> {
    pub fn len(&self) -> usize {
        self.slice.len()
    }

    pub(crate) fn raw(&self) -> &CudaSlice<T> {
        &self.slice
    }

    pub(crate) fn raw_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.slice
    }
}

/// Readbacks of at least this many bytes go through [`HostStaging`]. Into a fresh `Vec`
/// on an RTX 5070 Ti, the median staged copy took 0.58 ms against 1.04 ms direct at
/// 4 MiB and 0.79 ms against 2.17 ms at 8 MiB.
#[cfg(feature = "parallel")]
pub(crate) const STAGED_READBACK_MIN_BYTES: usize = 4 << 20;

#[cfg(feature = "parallel")]
const STAGING_SLOT_BYTES: usize = 64 << 20;

#[cfg(feature = "parallel")]
const STAGING_COPY_GRAIN: usize = 1 << 20;

/// Two pinned host slots that a large readback alternates between, so the device writes
/// of one chunk overlap the parallel copy of the previous chunk into pageable memory.
///
/// A direct copy into a fresh pageable `Vec` faults its pages in one at a time inside
/// the driver: 2 GiB took 330 to 520 ms against 127 to 138 ms staged.
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub(crate) struct HostStaging {
    stream: std::sync::Arc<CudaStream>,
    slots: [PinnedHostSlice<u8>; 2],
    /// The slots' addresses in the device's address space, for kernels that write a
    /// chunk straight into a slot.
    slot_devs: [sys::CUdeviceptr; 2],
    /// Recorded after each chunk's writes into the matching slot. The slots' own events
    /// are recorded only when the context tracks several streams.
    ready: [CudaEvent; 2],
    #[cfg(test)]
    pub(super) chunks: usize,
}

/// One staging slot as a chunk's device writes see it: `STAGING_SLOT_BYTES` of pinned
/// host memory at `host`, mapped into the device at `device`.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
pub(crate) struct StagingSlot {
    pub(crate) host: *mut u8,
    pub(crate) device: sys::CUdeviceptr,
}

#[cfg(feature = "parallel")]
impl HostStaging {
    pub(crate) fn new(stream: &std::sync::Arc<CudaStream>) -> Result<Self> {
        let context = stream.context();
        let slot = || {
            // SAFETY: a slot is read only after `ready` reports the device writes that
            // produced the bytes being read.
            unsafe {
                context.alloc_pinned_with_flags::<u8>(
                    STAGING_SLOT_BYTES,
                    sys::CU_MEMHOSTALLOC_DEVICEMAP,
                )
            }
            .map_err(|e| driver_err("alloc staging", e))
        };
        let event = || {
            context
                .new_event(None)
                .map_err(|e| driver_err("staging event", e))
        };
        let slots = [slot()?, slot()?];
        let device_ptr = |slot: &PinnedHostSlice<u8>| -> Result<sys::CUdeviceptr> {
            let host = slot.as_ptr().map_err(|e| driver_err("staging slot", e))?;
            let mut device = 0;
            // SAFETY: `host` starts a live pinned allocation made with
            // `CU_MEMHOSTALLOC_DEVICEMAP` in this context, which is bound to the thread,
            // and the call only writes its out parameter.
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, host.cast_mut().cast(), 0) }
                .result()
                .map_err(|e| driver_err("staging slot", e))?;
            Ok(device)
        };
        Ok(Self {
            stream: stream.clone(),
            slot_devs: [device_ptr(&slots[0])?, device_ptr(&slots[1])?],
            slots,
            ready: [event()?, event()?],
            #[cfg(test)]
            chunks: 0,
        })
    }

    fn copy_to_host<T: DeviceRepr>(&mut self, src: &CudaSlice<T>, host: &mut [T]) -> Result<()> {
        assert!(host.len() >= src.len());
        let bytes = src.num_bytes();
        // SAFETY: `host` holds at least `src.len()` values of the plain data type `T`,
        // so its first `bytes` bytes are in bounds, and the exclusive borrow of `host`
        // covers the byte view for its lifetime. The chunks carry `T`'s bytes verbatim,
        // as a direct `memcpy_dtoh` into `host` would.
        let dst = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        let stream = self.stream.clone();
        let (src_ptr, _src_guard) = src.device_ptr(&stream);
        self.stage(dst, |range, slot| {
            // SAFETY: `stage` hands out a slot of `STAGING_SLOT_BYTES >= range.len()`
            // bytes that no host reference covers until its `ready` event completes.
            let slot = unsafe { std::slice::from_raw_parts_mut(slot.host, range.len()) };
            // SAFETY: `src_ptr + range.start .. src_ptr + range.end` lies inside `src`'s
            // allocation, whose free is queued on this same stream and so runs after the
            // copy, even when an error returns before `ready` is waited.
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    slot,
                    src_ptr + range.start as u64,
                    stream.cu_stream(),
                )
            }
            .map_err(|e| driver_err("staged dtoh", e))
        })
    }

    /// Fill `dst` chunk by chunk through the slots. `fill(range, slot)` enqueues on the
    /// stream the device writes that put bytes `range` of the result at the start of
    /// `slot`; the context is bound to the thread before each call.
    pub(crate) fn stage(
        &mut self,
        dst: &mut [u8],
        mut fill: impl FnMut(std::ops::Range<usize>, StagingSlot) -> Result<()>,
    ) -> Result<()> {
        use rayon::prelude::*;

        let bytes = dst.len();
        let mut slot = |k: usize| -> Result<StagingSlot> {
            Ok(StagingSlot {
                host: self.slots[k]
                    .as_mut_ptr()
                    .map_err(|e| driver_err("staging slot", e))?,
                device: self.slot_devs[k],
            })
        };
        let slots = [slot(0)?, slot(1)?];
        let stream = &self.stream;
        let range = |k: usize| k * STAGING_SLOT_BYTES..bytes.min((k + 1) * STAGING_SLOT_BYTES);
        let chunks = bytes.div_ceil(STAGING_SLOT_BYTES);
        // Drain the stream on error or unwind before StagingCheckout returns HostStaging to Idle.
        let mut drain = DrainOnDrop {
            stream,
            armed: false,
        };
        for k in 0..=chunks {
            if k < chunks {
                // The copy out below may run unrelated rayon jobs on this thread, so bind
                // the context before each enqueue rather than once. No host reference to
                // the slot is live: the copy out of its previous chunk finished on this
                // thread before this enqueue.
                stream
                    .context()
                    .bind_to_thread()
                    .map_err(|e| driver_err("staged readback", e))?;
                drain.armed = true;
                fill(range(k), slots[k % 2])?;
                #[cfg(test)]
                {
                    self.chunks += 1;
                }
                self.ready[k % 2]
                    .record(stream)
                    .map_err(|e| driver_err("staging record", e))?;
            }
            if k > 0 {
                let out = range(k - 1);
                self.ready[(k - 1) % 2]
                    .synchronize()
                    .map_err(|e| driver_err("staged readback", e))?;
                // SAFETY: the event recorded after this chunk's writes has completed, so
                // the slot's first `out.len()` bytes are written, and the device writes
                // only the other slot until the next enqueue.
                let staged =
                    unsafe { std::slice::from_raw_parts(slots[(k - 1) % 2].host, out.len()) };
                dst[out]
                    .par_chunks_mut(STAGING_COPY_GRAIN)
                    .zip(staged.par_chunks(STAGING_COPY_GRAIN))
                    .for_each(|(d, s)| d.copy_from_slice(s));
            }
        }
        drain.armed = false;
        Ok(())
    }
}

#[cfg(feature = "parallel")]
struct DrainOnDrop<'a> {
    stream: &'a CudaStream,
    armed: bool,
}

#[cfg(feature = "parallel")]
impl Drop for DrainOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

#[cfg(feature = "parallel")]
impl Drop for HostStaging {
    fn drop(&mut self) {
        // A readback that returned early with an error can leave writes into a slot in
        // flight, possibly with no `ready` record after it, so drain the stream before
        // the slots free.
        let _ = self.stream.synchronize();
    }
}

impl<T: DeviceRepr> std::fmt::Debug for GpuBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("len", &self.slice.len())
            .finish()
    }
}
