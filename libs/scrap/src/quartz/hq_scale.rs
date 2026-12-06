//! Lanczos downscale of NV12 IOSurfaces on the GPU (Metal Performance Shaders).
//!
//! CGDisplayStream's own output scaling is fast but soft for non-integer ratios such as
//! 3840x2160 -> 2560x1440. Here the stream captures at backing size and each plane is
//! resampled with `MPSImageLanczosScale` straight into an NV12 IOSurface, without any
//! colour conversion.

use hbb_common::libc::c_void;
use objc::{
    class, msg_send,
    runtime::{Class, Object, NO},
    sel, sel_impl,
};
use std::ptr;

use super::ffi::*;

type Id = *mut Object;
type CVPixelBufferRef = *mut c_void;

const PIXEL_FORMAT_420V: u32 = 0x3432_3076;
const MTL_PIXEL_FORMAT_R8_UNORM: usize = 10;
const MTL_PIXEL_FORMAT_RG8_UNORM: usize = 30;
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
const MTL_TEXTURE_USAGE_SHADER_WRITE: usize = 2;
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
const MPS_IMAGE_EDGE_MODE_CLAMP: usize = 1;
const BUFFERS: usize = 3;

#[link(name = "Metal", kind = "framework")]
#[link(name = "MetalPerformanceShaders", kind = "framework")]
#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
    fn CVPixelBufferCreate(
        allocator: CFAllocatorRef,
        width: usize,
        height: usize,
        format: u32,
        attributes: CFDictionaryRef,
        out: *mut CVPixelBufferRef,
    ) -> i32;
    fn CVPixelBufferGetIOSurface(buffer: CVPixelBufferRef) -> IOSurfaceRef;
    static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;
    static kCVPixelBufferMetalCompatibilityKey: CFStringRef;
    fn IOSurfaceGetWidthOfPlane(buffer: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceGetHeightOfPlane(buffer: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceGetUseCount(buffer: IOSurfaceRef) -> i32;
}

pub struct HqScaler {
    device: Id,
    queue: Id,
    kernel: Id,
    buffers: Vec<CVPixelBufferRef>,
    next: usize,
}

// The Metal objects are only used from the capturer's thread, one call at a time.
unsafe impl Send for HqScaler {}

impl HqScaler {
    pub fn new(width: usize, height: usize) -> Option<HqScaler> {
        unsafe {
            let kernel_class = Class::get("MPSImageLanczosScale")?;
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return None;
            }
            let mut scaler = HqScaler {
                device,
                queue: msg_send![device, newCommandQueue],
                kernel: ptr::null_mut(),
                buffers: Vec::new(),
                next: 0,
            };
            let kernel: Id = msg_send![kernel_class, alloc];
            scaler.kernel = msg_send![kernel, initWithDevice: device];
            if scaler.queue.is_null() || scaler.kernel.is_null() {
                return None;
            }
            let _: () = msg_send![scaler.kernel, setEdgeMode: MPS_IMAGE_EDGE_MODE_CLAMP];
            let empty = CFDictionaryCreate(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let keys = [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ];
            let values = [empty, cfbool(true)];
            let attributes = CFDictionaryCreate(
                ptr::null_mut(),
                keys.as_ptr(),
                values.as_ptr(),
                keys.len() as _,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            CFRelease(empty);
            for _ in 0..BUFFERS {
                let mut buffer: CVPixelBufferRef = ptr::null_mut();
                let status = CVPixelBufferCreate(
                    ptr::null_mut(),
                    width,
                    height,
                    PIXEL_FORMAT_420V,
                    attributes,
                    &mut buffer,
                );
                if status != 0 || buffer.is_null() || CVPixelBufferGetIOSurface(buffer).is_null() {
                    CFRelease(attributes);
                    return None;
                }
                scaler.buffers.push(buffer);
            }
            CFRelease(attributes);
            Some(scaler)
        }
    }

    unsafe fn plane_texture(&self, surface: IOSurfaceRef, plane: usize, usage: usize) -> Id {
        let format = if plane == 0 {
            MTL_PIXEL_FORMAT_R8_UNORM
        } else {
            MTL_PIXEL_FORMAT_RG8_UNORM
        };
        let descriptor: Id = msg_send![class!(MTLTextureDescriptor),
            texture2DDescriptorWithPixelFormat: format
            width: IOSurfaceGetWidthOfPlane(surface, plane)
            height: IOSurfaceGetHeightOfPlane(surface, plane)
            mipmapped: NO];
        if descriptor.is_null() {
            return ptr::null_mut();
        }
        let _: () = msg_send![descriptor, setUsage: usage];
        msg_send![self.device, newTextureWithDescriptor: descriptor iosurface: surface plane: plane]
    }

    /// Resamples a bi-planar 4:2:0 surface into the next free output surface. The returned
    /// surface is owned by the scaler; wrap it in a `Frame` (which retains it) before use.
    pub fn scale(&mut self, source: IOSurfaceRef) -> Result<IOSurfaceRef, &'static str> {
        unsafe {
            if IOSurfaceGetPlaneCount(source) < 2 {
                return Err("source is not bi-planar");
            }
            // The owning CVPixelBuffer itself holds one use count; anything above that is a
            // Frame or the encoder still reading the surface.
            let target = (0..BUFFERS)
                .map(|i| (self.next + i) % BUFFERS)
                .map(|i| (i, CVPixelBufferGetIOSurface(self.buffers[i])))
                .find(|(_, surface)| IOSurfaceGetUseCount(*surface) <= 1);
            let (index, target) = target.ok_or("no free output buffer")?;
            self.next = (index + 1) % BUFFERS;
            objc::rc::autoreleasepool(|| {
                let command_buffer: Id = msg_send![self.queue, commandBuffer];
                if command_buffer.is_null() {
                    return Err("no command buffer");
                }
                let mut textures = Vec::with_capacity(4);
                let mut result = Ok(target);
                for plane in 0..2 {
                    let src = self.plane_texture(source, plane, MTL_TEXTURE_USAGE_SHADER_READ);
                    let dst = self.plane_texture(
                        target,
                        plane,
                        MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_SHADER_WRITE,
                    );
                    textures.push(src);
                    textures.push(dst);
                    if src.is_null() || dst.is_null() {
                        result = Err("texture from IOSurface failed");
                        break;
                    }
                    let _: () = msg_send![self.kernel,
                        encodeToCommandBuffer: command_buffer
                        sourceTexture: src
                        destinationTexture: dst];
                }
                if result.is_ok() {
                    let _: () = msg_send![command_buffer, commit];
                    let _: () = msg_send![command_buffer, waitUntilCompleted];
                    let status: usize = msg_send![command_buffer, status];
                    if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                        result = Err("GPU command buffer did not complete");
                    }
                }
                for texture in textures.into_iter().filter(|t| !t.is_null()) {
                    let _: () = msg_send![texture, release];
                }
                result
            })
        }
    }
}

impl Drop for HqScaler {
    fn drop(&mut self) {
        unsafe {
            for buffer in self.buffers.drain(..) {
                CFRelease(buffer);
            }
            for object in [self.kernel, self.queue, self.device] {
                if !object.is_null() {
                    let _: () = msg_send![object, release];
                }
            }
        }
    }
}
