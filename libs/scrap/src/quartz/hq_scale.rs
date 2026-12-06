//! Downscale of NV12 IOSurfaces on the GPU.
//!
//! CGDisplayStream's own output scaling is fast but soft for non-integer ratios such as
//! 3840x2160 -> 2560x1440. Here the stream captures at backing size and the frame is
//! resampled straight into an NV12 IOSurface, without any colour conversion, by either
//! `VTPixelTransferSession` (default: ~2.8 ms with a flat p95 for 4K -> 1440p on M-series) or
//! `MPSImageLanczosScale` per plane (slightly sharper, but p95 spikes to ~7.5 ms).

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
type VTPixelTransferSessionRef = *mut c_void;

const PIXEL_FORMAT_420V: u32 = 0x3432_3076;
const MTL_PIXEL_FORMAT_R8_UNORM: usize = 10;
const MTL_PIXEL_FORMAT_RG8_UNORM: usize = 30;
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
const MTL_TEXTURE_USAGE_SHADER_WRITE: usize = 2;
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
const MPS_IMAGE_EDGE_MODE_CLAMP: usize = 1;
const BUFFERS: usize = 4;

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
    fn CVPixelBufferCreateWithIOSurface(
        allocator: CFAllocatorRef,
        surface: IOSurfaceRef,
        attributes: CFDictionaryRef,
        out: *mut CVPixelBufferRef,
    ) -> i32;
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    fn VTPixelTransferSessionCreate(
        allocator: CFAllocatorRef,
        out: *mut VTPixelTransferSessionRef,
    ) -> i32;
    fn VTPixelTransferSessionTransferImage(
        session: VTPixelTransferSessionRef,
        source: CVPixelBufferRef,
        destination: CVPixelBufferRef,
    ) -> i32;
    fn VTPixelTransferSessionInvalidate(session: VTPixelTransferSessionRef);
    fn VTSessionSetProperty(session: *mut c_void, key: CFStringRef, value: *mut c_void) -> i32;
    static kVTPixelTransferPropertyKey_RealTime: CFStringRef;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HqScaleImpl {
    VideoToolbox,
    Lanczos,
}

impl HqScaleImpl {
    pub fn name(self) -> &'static str {
        match self {
            HqScaleImpl::VideoToolbox => "vt",
            HqScaleImpl::Lanczos => "mps-lanczos",
        }
    }
}

enum Engine {
    VideoToolbox(VTPixelTransferSessionRef),
    Lanczos { device: Id, queue: Id, kernel: Id },
}

pub struct HqScaler {
    engine: Engine,
    buffers: Vec<CVPixelBufferRef>,
    next: usize,
}

// The engine is only used from the capturer's dispatch queue, one call at a time.
unsafe impl Send for HqScaler {}

impl HqScaler {
    pub fn new(width: usize, height: usize, kind: HqScaleImpl) -> Option<HqScaler> {
        unsafe {
            let engine = match kind {
                HqScaleImpl::VideoToolbox => Self::video_toolbox()?,
                HqScaleImpl::Lanczos => Self::lanczos()?,
            };
            let mut scaler = HqScaler {
                engine,
                buffers: Vec::new(),
                next: 0,
            };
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

    unsafe fn video_toolbox() -> Option<Engine> {
        let mut session: VTPixelTransferSessionRef = ptr::null_mut();
        if VTPixelTransferSessionCreate(ptr::null_mut(), &mut session) != 0 || session.is_null() {
            return None;
        }
        VTSessionSetProperty(session, kVTPixelTransferPropertyKey_RealTime, cfbool(true));
        Some(Engine::VideoToolbox(session))
    }

    unsafe fn lanczos() -> Option<Engine> {
        let kernel_class = Class::get("MPSImageLanczosScale")?;
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            return None;
        }
        let queue: Id = msg_send![device, newCommandQueue];
        let kernel: Id = msg_send![kernel_class, alloc];
        let kernel: Id = msg_send![kernel, initWithDevice: device];
        let engine = Engine::Lanczos {
            device,
            queue,
            kernel,
        };
        if queue.is_null() || kernel.is_null() {
            drop_engine(&engine);
            return None;
        }
        let _: () = msg_send![kernel, setEdgeMode: MPS_IMAGE_EDGE_MODE_CLAMP];
        Some(engine)
    }

    unsafe fn plane_texture(device: Id, surface: IOSurfaceRef, plane: usize, usage: usize) -> Id {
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
        msg_send![device, newTextureWithDescriptor: descriptor iosurface: surface plane: plane]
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
            match self.engine {
                Engine::VideoToolbox(session) => {
                    let mut wrapped: CVPixelBufferRef = ptr::null_mut();
                    if CVPixelBufferCreateWithIOSurface(
                        ptr::null_mut(),
                        source,
                        ptr::null_mut(),
                        &mut wrapped,
                    ) != 0
                        || wrapped.is_null()
                    {
                        return Err("CVPixelBuffer from IOSurface failed");
                    }
                    let status =
                        VTPixelTransferSessionTransferImage(session, wrapped, self.buffers[index]);
                    CFRelease(wrapped);
                    if status != 0 {
                        return Err("VTPixelTransferSessionTransferImage failed");
                    }
                    Ok(target)
                }
                Engine::Lanczos {
                    device,
                    queue,
                    kernel,
                } => Self::lanczos_scale(device, queue, kernel, source, target),
            }
        }
    }

    unsafe fn lanczos_scale(
        device: Id,
        queue: Id,
        kernel: Id,
        source: IOSurfaceRef,
        target: IOSurfaceRef,
    ) -> Result<IOSurfaceRef, &'static str> {
        objc::rc::autoreleasepool(|| {
            let command_buffer: Id = msg_send![queue, commandBuffer];
            if command_buffer.is_null() {
                return Err("no command buffer");
            }
            let mut textures = Vec::with_capacity(4);
            let mut result = Ok(target);
            for plane in 0..2 {
                let src = Self::plane_texture(device, source, plane, MTL_TEXTURE_USAGE_SHADER_READ);
                let dst = Self::plane_texture(
                    device,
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
                let _: () = msg_send![kernel,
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

unsafe fn drop_engine(engine: &Engine) {
    match *engine {
        Engine::VideoToolbox(session) => {
            VTPixelTransferSessionInvalidate(session);
            CFRelease(session);
        }
        Engine::Lanczos {
            device,
            queue,
            kernel,
        } => {
            for object in [kernel, queue, device] {
                if !object.is_null() {
                    let _: () = msg_send![object, release];
                }
            }
        }
    }
}

impl Drop for HqScaler {
    fn drop(&mut self) {
        unsafe {
            for buffer in self.buffers.drain(..) {
                CFRelease(buffer);
            }
            drop_engine(&self.engine);
        }
    }
}
