use std::{ops, ptr, slice};

use super::ffi::*;

pub struct Frame {
    surface: IOSurfaceRef,
    inner: &'static [u8],
    bgra: Vec<u8>,
    bgra_stride: usize,
    plane0: *const u8,
    plane0_len: usize,
}

impl Frame {
    pub unsafe fn new(surface: IOSurfaceRef) -> Frame {
        CFRetain(surface);
        IOSurfaceIncrementUseCount(surface);

        IOSurfaceLock(surface, SURFACE_LOCK_READ_ONLY, ptr::null_mut());

        let inner = slice::from_raw_parts(
            IOSurfaceGetBaseAddress(surface) as *const u8,
            IOSurfaceGetAllocSize(surface),
        );

        Frame {
            surface,
            inner,
            bgra: Vec::new(),
            bgra_stride: 0,
            plane0: ptr::null(),
            plane0_len: 0,
        }
    }

    #[inline]
    pub fn inner(&self) -> &[u8] {
        self.inner
    }

    pub fn stride(&self) -> usize {
        self.bgra_stride
    }

    pub fn surface_to_bgra<'a>(&'a mut self, h: usize, zero_copy: bool) {
        unsafe {
            let plane0 = IOSurfaceGetBaseAddressOfPlane(self.surface, 0);
            self.bgra_stride = IOSurfaceGetBytesPerRowOfPlane(self.surface, 0);
            let len = self.bgra_stride * h;
            let base = self.inner.as_ptr() as usize;
            let fits = (plane0 as usize) >= base
                && (plane0 as usize - base).saturating_add(len) <= self.inner.len();
            if zero_copy && !plane0.is_null() && fits {
                // The surface stays locked read-only until this frame is dropped.
                self.plane0 = plane0 as *const u8;
                self.plane0_len = len;
                return;
            }
            self.plane0 = ptr::null();
            self.plane0_len = 0;
            self.bgra.resize(len, 0);
            std::ptr::copy_nonoverlapping(plane0 as _, self.bgra.as_mut_ptr(), len);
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
            IOSurfaceUnlock(self.surface, SURFACE_LOCK_READ_ONLY, ptr::null_mut());

            IOSurfaceDecrementUseCount(self.surface);
            CFRelease(self.surface);
        }
    }
}
