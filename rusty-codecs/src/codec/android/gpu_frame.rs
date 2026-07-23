//! GPU-resident frame wrapper for Android HardwareBuffer-backed images.
//!
//! Wraps an [`ndk::media::image_reader::Image`] that holds a reference to a
//! HardwareBuffer produced by MediaCodec's Surface output mode. Implements
//! [`GpuFrameInner`] so that frames flow through the standard `VideoFrame`
//! pipeline without CPU pixel access on the hot path.

use std::fmt;

use anyhow::{Context, Result};
use image::RgbaImage;
use ndk::{
    hardware_buffer::{HardwareBuffer, HardwareBufferUsage},
    media::image_reader::Image,
};

use crate::{
    format::{GpuFrameInner, GpuPixelFormat, HardwareBufferInfo, NativeFrameHandle, Nv12Planes},
    processing::convert::{nv12_to_rgba_data, nv21_to_rgba_data},
};

/// Guard that ensures a locked [`HardwareBuffer`] is unlocked on drop.
struct HardwareBufferLockGuard<'a> {
    buffer: &'a HardwareBuffer,
}

impl Drop for HardwareBufferLockGuard<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.buffer.unlock() {
            tracing::error!("HardwareBuffer unlock failed in drop: {e}");
        }
    }
}

/// GPU-resident frame backed by an Android HardwareBuffer.
///
/// Holds an [`Image`] acquired from an `ImageReader`. The image keeps the
/// underlying `AHardwareBuffer` alive via the NDK's internal refcount.
/// Dropping this struct releases the image back to the ImageReader's buffer
/// queue.
pub(crate) struct AndroidGpuFrame {
    image: Image,
    width: u32,
    height: u32,
    y_stride: u32,
    uv_offset: u32,
    uv_stride: u32,
    /// Whether the decoder outputs NV21 (VU interleaved) instead of NV12.
    is_nv21: bool,
}

impl fmt::Debug for AndroidGpuFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AndroidGpuFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

// SAFETY: The Image wraps an AImage pointer. The NDK AImage API is
// thread-safe for read-only access once acquired, and we never mutate
// the image after construction.
unsafe impl Send for AndroidGpuFrame {}
unsafe impl Sync for AndroidGpuFrame {}

impl AndroidGpuFrame {
    /// Creates a new GPU frame from an acquired ImageReader image.
    ///
    /// The caller provides the decoded dimensions and NV12 plane layout
    /// obtained from the MediaCodec output format.
    pub(crate) fn new(
        image: Image,
        width: u32,
        height: u32,
        y_stride: u32,
        uv_offset: u32,
        uv_stride: u32,
        is_nv21: bool,
    ) -> Self {
        Self {
            image,
            width,
            height,
            y_stride,
            uv_offset,
            uv_stride,
            is_nv21,
        }
    }

    /// Try to read RGBA via the Image plane API (AImage_getPlaneData).
    /// Returns None if the plane API is unavailable (some devices/drivers
    /// don't support it for MediaCodec Surface output images).
    fn try_download_rgba_via_plane_api(&self) -> Option<Result<RgbaImage>> {
        let result = (|| {
            let y_data = self.image.plane_data(0).map_err(|e| {
                anyhow::anyhow!("plane_data(0) failed: {e:?}")
            })?;
            let y_row_stride = self.image.plane_row_stride(0).map_err(|e| {
                anyhow::anyhow!("plane_row_stride(0) failed: {e:?}")
            })? as u32;

            let u_data = self.image.plane_data(1).map_err(|e| {
                anyhow::anyhow!("plane_data(1) failed: {e:?}")
            })?;
            let v_data = self.image.plane_data(2).map_err(|e| {
                anyhow::anyhow!("plane_data(2) failed: {e:?}")
            })?;
            let uv_row_stride = self.image.plane_row_stride(1).map_err(|e| {
                anyhow::anyhow!("plane_row_stride(1) failed: {e:?}")
            })? as u32;

            // Determine NV12 vs NV21 by comparing plane memory addresses.
            let is_nv12 = u_data.as_ptr() < v_data.as_ptr();

            let w = self.width;
            let h = self.height;

            let rgba = if is_nv12 {
                nv12_to_rgba_data(y_data, y_row_stride, u_data, uv_row_stride, w, h)?
            } else {
                nv21_to_rgba_data(y_data, y_row_stride, v_data, uv_row_stride, w, h)?
            };

            RgbaImage::from_raw(w, h, rgba)
                .context("RGBA data size does not match dimensions")
        })();

        match &result {
            Ok(_) => Some(result),
            Err(e) => {
                tracing::debug!("Image plane API unavailable, falling back to HardwareBuffer: {e}");
                None
            }
        }
    }

    /// Fallback: lock the HardwareBuffer and read NV12/NV21 data directly.
    fn download_rgba_via_hardware_buffer(&self) -> Result<RgbaImage> {
        let hw_buf = self
            .image
            .hardware_buffer()
            .map_err(|e| anyhow::anyhow!("failed to get HardwareBuffer from Image: {e:?}"))?;

        let ptr = hw_buf
            .lock(
                HardwareBufferUsage::CPU_READ_OFTEN,
                None,
                None,
            )
            .context("HardwareBuffer lock for CPU read failed")?;

        let _guard = HardwareBufferLockGuard { buffer: &hw_buf };

        let w = self.width;
        let h = self.height;
        let y_stride = self.y_stride;
        let uv_offset = self.uv_offset as usize;
        let uv_stride = self.uv_stride;

        let y_plane_size = (y_stride * h) as usize;
        let uv_plane_size = (uv_stride * (h / 2)) as usize;

        let (y_data, uv_data) = unsafe {
            let base = ptr as *const u8;
            let y = std::slice::from_raw_parts(base, y_plane_size);
            let uv = std::slice::from_raw_parts(base.add(uv_offset), uv_plane_size);
            (y, uv)
        };

        let rgba = if self.is_nv21 {
            nv21_to_rgba_data(y_data, y_stride, uv_data, uv_stride, w, h)?
        } else {
            nv12_to_rgba_data(y_data, y_stride, uv_data, uv_stride, w, h)?
        };

        drop(_guard);

        RgbaImage::from_raw(w, h, rgba)
            .context("RGBA data size does not match dimensions")
    }
}

impl GpuFrameInner for AndroidGpuFrame {
    fn download_rgba(&self) -> Result<RgbaImage> {
        // Prefer the Image plane API which handles vendor-specific layouts.
        // Fall back to direct HardwareBuffer access if unavailable.
        if let Some(result) = self.try_download_rgba_via_plane_api() {
            return result;
        }
        self.download_rgba_via_hardware_buffer()
    }

    fn gpu_pixel_format(&self) -> GpuPixelFormat {
        GpuPixelFormat::Nv12
    }

    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn download_nv12(&self) -> Option<Result<Nv12Planes>> {
        Some((|| {
            // Try Image plane API first.
            if let Ok(y_data) = self.image.plane_data(0) {
                if let (Ok(u_data), Ok(v_data)) = (
                    self.image.plane_data(1),
                    self.image.plane_data(2),
                ) {
                    let y_row_stride = self
                        .image
                        .plane_row_stride(0)
                        .unwrap_or(self.y_stride as i32) as u32;
                    let uv_row_stride = self
                        .image
                        .plane_row_stride(1)
                        .unwrap_or(self.uv_stride as i32) as u32;

                    let is_nv12 = u_data.as_ptr() < v_data.as_ptr();
                    let uv_vec = if is_nv12 {
                        u_data.to_vec()
                    } else {
                        let mut swapped = v_data.to_vec();
                        for pair in swapped.chunks_exact_mut(2) {
                            pair.swap(0, 1);
                        }
                        swapped
                    };

                    return Ok(Nv12Planes {
                        y_data: y_data.to_vec(),
                        y_stride: y_row_stride,
                        uv_data: uv_vec,
                        uv_stride: uv_row_stride,
                        width: self.width,
                        height: self.height,
                    });
                }
            }

            // Fallback: HardwareBuffer lock.
            let hw_buf = self
                .image
                .hardware_buffer()
                .map_err(|e| anyhow::anyhow!("failed to get HardwareBuffer: {e:?}"))?;

            let ptr = hw_buf
                .lock(HardwareBufferUsage::CPU_READ_OFTEN, None, None)
                .context("HardwareBuffer lock for NV12 download failed")?;

            let _guard = HardwareBufferLockGuard { buffer: &hw_buf };

            let y_plane_size = (self.y_stride * self.height) as usize;
            let uv_plane_size = (self.uv_stride * (self.height / 2)) as usize;

            let (y_vec, uv_vec) = unsafe {
                let base = ptr as *const u8;
                let y = std::slice::from_raw_parts(base, y_plane_size).to_vec();
                let uv =
                    std::slice::from_raw_parts(base.add(self.uv_offset as usize), uv_plane_size)
                        .to_vec();
                (y, uv)
            };

            drop(_guard);

            Ok(Nv12Planes {
                y_data: y_vec,
                y_stride: self.y_stride,
                uv_data: uv_vec,
                uv_stride: self.uv_stride,
                width: self.width,
                height: self.height,
            })
        })())
    }

    fn native_handle(&self) -> Option<NativeFrameHandle> {
        let hw_buf = self.image.hardware_buffer().ok()?;
        let owned = hw_buf.acquire();
        Some(NativeFrameHandle::HardwareBuffer(HardwareBufferInfo {
            buffer: owned,
            width: self.width,
            height: self.height,
            y_stride: self.y_stride,
            uv_offset: self.uv_offset,
            uv_stride: self.uv_stride,
        }))
    }
}
