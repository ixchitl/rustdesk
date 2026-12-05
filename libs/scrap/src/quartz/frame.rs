use std::{ops, ptr, slice};

use super::ffi::*;

pub struct Frame {
    surface: IOSurfaceRef,
    locked: bool,
    inner: &'static [u8],
    bgra: Vec<u8>,
    bgra_stride: usize,
    plane0: *const u8,
    plane0_len: usize,
    uv_plane: *const u8,
    uv_len: usize,
    uv_stride: usize,
}

impl Frame {
    /// Retains the surface. It is only locked for CPU access by `lock`, so frames
    /// that are replaced before being consumed never touch the surface lock.
    pub unsafe fn new(surface: IOSurfaceRef) -> Frame {
        CFRetain(surface);
        IOSurfaceIncrementUseCount(surface);

        Frame {
            surface,
            locked: false,
            inner: &[],
            bgra: Vec::new(),
            bgra_stride: 0,
            plane0: ptr::null(),
            plane0_len: 0,
            uv_plane: ptr::null(),
            uv_len: 0,
            uv_stride: 0,
        }
    }

    pub fn lock(&mut self) {
        if self.locked {
            return;
        }
        unsafe {
            IOSurfaceLock(self.surface, SURFACE_LOCK_READ_ONLY, ptr::null_mut());
            self.inner = slice::from_raw_parts(
                IOSurfaceGetBaseAddress(self.surface) as *const u8,
                IOSurfaceGetAllocSize(self.surface),
            );
        }
        self.locked = true;
    }

    #[inline]
    pub fn inner(&mut self) -> &[u8] {
        self.lock();
        self.inner
    }

    pub fn surface(&self) -> IOSurfaceRef {
        self.surface
    }

    pub fn stride(&self) -> usize {
        self.bgra_stride
    }

    pub fn is_nv12(&self) -> bool {
        !self.uv_plane.is_null()
    }

    pub fn uv_plane(&self) -> Option<(&[u8], usize)> {
        if self.uv_plane.is_null() {
            return None;
        }
        Some((
            unsafe { slice::from_raw_parts(self.uv_plane, self.uv_len) },
            self.uv_stride,
        ))
    }

    fn fits(&self, p: *const u8, len: usize) -> bool {
        let base = self.inner.as_ptr() as usize;
        !p.is_null()
            && (p as usize) >= base
            && (p as usize - base).saturating_add(len) <= self.inner.len()
    }

    /// Exposes the Y and UV planes of a bi-planar 4:2:0 surface without copying.
    pub fn surface_to_nv12(&mut self, h: usize) -> bool {
        self.lock();
        unsafe {
            if IOSurfaceGetPlaneCount(self.surface) < 2 {
                return false;
            }
            let y = IOSurfaceGetBaseAddressOfPlane(self.surface, 0) as *const u8;
            let uv = IOSurfaceGetBaseAddressOfPlane(self.surface, 1) as *const u8;
            let y_stride = IOSurfaceGetBytesPerRowOfPlane(self.surface, 0);
            let uv_stride = IOSurfaceGetBytesPerRowOfPlane(self.surface, 1);
            let y_len = y_stride * h;
            let uv_len = uv_stride * ((h + 1) / 2);
            if !self.fits(y, y_len) || !self.fits(uv, uv_len) {
                return false;
            }
            self.plane0 = y;
            self.plane0_len = y_len;
            self.bgra_stride = y_stride;
            self.uv_plane = uv;
            self.uv_len = uv_len;
            self.uv_stride = uv_stride;
        }
        true
    }

    pub fn surface_to_bgra<'a>(&'a mut self, h: usize, zero_copy: bool) {
        self.lock();
        unsafe {
            let plane0 = IOSurfaceGetBaseAddressOfPlane(self.surface, 0) as *const u8;
            self.bgra_stride = IOSurfaceGetBytesPerRowOfPlane(self.surface, 0);
            let len = self.bgra_stride * h;
            if zero_copy && self.fits(plane0, len) {
                // The surface stays locked read-only until this frame is dropped.
                self.plane0 = plane0;
                self.plane0_len = len;
                return;
            }
            self.plane0 = ptr::null();
            self.plane0_len = 0;
            self.bgra.resize(len, 0);
            std::ptr::copy_nonoverlapping(plane0, self.bgra.as_mut_ptr(), len);
            // The copy no longer needs CPU access to the surface.
            IOSurfaceUnlock(self.surface, SURFACE_LOCK_READ_ONLY, ptr::null_mut());
            self.locked = false;
            self.inner = &[];
        }
    }
}

impl ops::Deref for Frame {
    type Target = [u8];
    fn deref<'a>(&'a self) -> &'a [u8] {
        if !self.plane0.is_null() {
            return unsafe { slice::from_raw_parts(self.plane0, self.plane0_len) };
        }
        &self.bgra
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe {
            if self.locked {
                IOSurfaceUnlock(self.surface, SURFACE_LOCK_READ_ONLY, ptr::null_mut());
            }
            IOSurfaceDecrementUseCount(self.surface);
            CFRelease(self.surface);
        }
    }
}
