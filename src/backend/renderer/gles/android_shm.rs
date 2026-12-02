//! Android: SHM buffers through AHardwareBuffers instead of glTexImage2D.
//!
//! The vendor GL drivers' texture upload converts every frame into the GPU's tiled layout on the
//! CPU, which costs more than the copy itself. Here each surface gets a small ring of linear
//! AHardwareBuffers, each bound to a GL texture through an EGLImage; a commit is a plain `memcpy`
//! of the rows that changed since that ring slot was last written, and the texture samples the
//! buffer directly. The slot written next is the one the GPU used longest ago, and its read fences
//! are waited for before the CPU writes it. Formats are the 8-bit RGB(A) ones (the ARGB / XRGB
//! byte order is swizzled when sampling); anything else, or a failure, uses the GL upload.
//! `/data/local/tmp/enz-shm-ahb-off` (present when the app starts) turns it off, to compare.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

use super::{ffi, GlesError, GlesRenderer, GlesTexture, GlesTextureInternal};
use crate::backend::allocator::Fourcc;
use crate::backend::egl::ffi::egl;
use crate::backend::renderer::{BufferCoord, ContextId, Renderer};
use crate::utils::{Rectangle, Size};

#[repr(C)]
struct AHardwareBufferDesc {
    width: u32,
    height: u32,
    layers: u32,
    format: u32,
    usage: u64,
    stride: u32,
    rfu0: u32,
    rfu1: u64,
}

#[repr(C)]
struct AHardwareBuffer {
    _private: [u8; 0],
}

/// libnativewindow's AHardwareBuffer functions, looked up at run time (the NDK links them only
/// from API 26; the app builds for an older API level)
struct Ahb {
    allocate: unsafe extern "C" fn(*const AHardwareBufferDesc, *mut *mut AHardwareBuffer) -> i32,
    describe: unsafe extern "C" fn(*const AHardwareBuffer, *mut AHardwareBufferDesc),
    lock: unsafe extern "C" fn(*mut AHardwareBuffer, u64, i32, *const c_void, *mut *mut c_void) -> i32,
    unlock: unsafe extern "C" fn(*mut AHardwareBuffer, *mut i32) -> i32,
    release: unsafe extern "C" fn(*mut AHardwareBuffer),
}

fn ahb_fns() -> Option<&'static Ahb> {
    static AHB: std::sync::OnceLock<Option<Ahb>> = std::sync::OnceLock::new();
    AHB.get_or_init(|| unsafe {
        let lib = libc::dlopen(c"libnativewindow.so".as_ptr(), libc::RTLD_NOW);
        if lib.is_null() {
            return None;
        }
        let sym = |name: &std::ffi::CStr| {
            let p = libc::dlsym(lib, name.as_ptr());
            (!p.is_null()).then_some(p)
        };
        Some(Ahb {
            allocate: std::mem::transmute(sym(c"AHardwareBuffer_allocate")?),
            describe: std::mem::transmute(sym(c"AHardwareBuffer_describe")?),
            lock: std::mem::transmute(sym(c"AHardwareBuffer_lock")?),
            unlock: std::mem::transmute(sym(c"AHardwareBuffer_unlock")?),
            release: std::mem::transmute(sym(c"AHardwareBuffer_release")?),
        })
    })
    .as_ref()
}

const FORMAT_R8G8B8A8_UNORM: u32 = 1;
const FORMAT_R8G8B8X8_UNORM: u32 = 2;
const USAGE_CPU_WRITE_RARELY: u64 = 2 << 4;
const USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;
const EGL_NATIVE_BUFFER_ANDROID: u32 = 0x3140;
const EGL_IMAGE_PRESERVED_KHR: i32 = 0x30D2;
const TEXTURE_SWIZZLE_R: u32 = 0x8E42;
const TEXTURE_SWIZZLE_B: u32 = 0x8E44;
const GL_RED: i32 = 0x1903;
const GL_BLUE: i32 = 0x1905;

/// Ring slots per surface: one being shown, one the GPU may still read, one to write
const SLOTS: usize = 3;

struct Slot {
    ahb: *mut AHardwareBuffer,
    /// row length of the buffer, in pixels
    stride: u32,
    texture: Arc<GlesTextureInternal>,
    /// the commit last copied into it (0: never)
    seq: u64,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // (the EGLImage holds its own reference; the texture's cleanup destroys that)
        if let Some(f) = ahb_fns() {
            unsafe { (f.release)(self.ahb) };
        }
    }
}

/// A surface's AHardwareBuffer ring (per GL context)
#[derive(Default)]
pub(super) struct AhbRing {
    slots: Vec<Option<Slot>>,
    size: Size<i32, BufferCoord>,
    fourcc: Option<Fourcc>,
    seq: u64,
    /// each commit's damage (empty: everything), the last few
    history: VecDeque<(u64, Vec<Rectangle<i32, BufferCoord>>)>,
}
// Slots are only touched with the renderer's context current, under the surface's lock
unsafe impl Send for AhbRing {}
unsafe impl Sync for AhbRing {}

pub(super) type AhbRings = Mutex<Vec<(ContextId<GlesTexture>, AhbRing)>>;

/// The SHM formats this path takes: (buffer format, swap red and blue, has alpha)
fn ahb_format(fourcc: Fourcc) -> Option<(u32, bool, bool)> {
    match fourcc {
        Fourcc::Argb8888 => Some((FORMAT_R8G8B8A8_UNORM, true, true)),
        Fourcc::Xrgb8888 => Some((FORMAT_R8G8B8X8_UNORM, true, false)),
        Fourcc::Abgr8888 => Some((FORMAT_R8G8B8A8_UNORM, false, true)),
        Fourcc::Xbgr8888 => Some((FORMAT_R8G8B8X8_UNORM, false, false)),
        _ => None,
    }
}

/// Damage from several commits as regions that don't overlap (each pixel copied once): overlapping
/// rectangles become their bounding box, and when the rectangles cover most of their bounding box
/// anyway, that box is copied in one go
fn merge(mut rects: Vec<Rectangle<i32, BufferCoord>>) -> Vec<Rectangle<i32, BufferCoord>> {
    let area = |r: &Rectangle<i32, BufferCoord>| r.size.w as i64 * r.size.h as i64;
    let Some(bbox) = rects.iter().copied().reduce(|a, b| a.merge(b)) else {
        return rects;
    };
    if rects.iter().map(area).sum::<i64>() * 2 >= area(&bbox) {
        return vec![bbox];
    }
    let mut out: Vec<Rectangle<i32, BufferCoord>> = Vec::new();
    while let Some(mut r) = rects.pop() {
        // grow it by everything it touches, until nothing left overlaps it
        loop {
            let before = rects.len() + out.len();
            rects.retain(|o| if o.overlaps(r) { r = r.merge(*o); false } else { true });
            out.retain(|o| if o.overlaps(r) { r = r.merge(*o); false } else { true });
            if rects.len() + out.len() == before {
                break;
            }
        }
        out.push(r);
    }
    out
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::path::Path::new("/data/local/tmp/enz-shm-ahb-off").exists())
}

impl GlesRenderer {
    fn ahb_slot(&mut self, size: Size<i32, BufferCoord>, fourcc: Fourcc) -> Result<Slot, GlesError> {
        let (format, swap_rb, has_alpha) = ahb_format(fourcc).ok_or(GlesError::MappingError)?;
        let desc = AHardwareBufferDesc {
            width: size.w as u32,
            height: size.h as u32,
            layers: 1,
            format,
            // (write *rarely*, though it's written every frame: gralloc then maps it uncached, so
            // locking and unlocking need no cache maintenance; mapped cached ("often"), the kernel's
            // cache flushes on every lock and unlock cost almost half the copy again)
            usage: USAGE_CPU_WRITE_RARELY | USAGE_GPU_SAMPLED_IMAGE,
            stride: 0,
            rfu0: 0,
            rfu1: 0,
        };
        let mut ahb = std::ptr::null_mut();
        let f = ahb_fns().ok_or(GlesError::MappingError)?;
        if unsafe { (f.allocate)(&desc, &mut ahb) } != 0 || ahb.is_null() {
            return Err(GlesError::MappingError);
        }
        let mut real = AHardwareBufferDesc { stride: 0, ..desc };
        unsafe { (f.describe)(ahb, &mut real) };

        type GetClientBuffer = unsafe extern "C" fn(*const AHardwareBuffer) -> *const c_void;
        let image = unsafe {
            self.egl.make_current()?;
            let get = crate::backend::egl::get_proc_address("eglGetNativeClientBufferANDROID");
            if get.is_null() {
                (f.release)(ahb);
                return Err(GlesError::MappingError);
            }
            let get: GetClientBuffer = std::mem::transmute(get);
            let attribs = [EGL_IMAGE_PRESERVED_KHR, egl::TRUE as i32, egl::NONE as i32];
            egl::CreateImageKHR(
                self.egl.display().get_display_handle().handle,
                egl::NO_CONTEXT,
                EGL_NATIVE_BUFFER_ANDROID,
                get(ahb) as egl::types::EGLClientBuffer,
                attribs.as_ptr(),
            )
        };
        if image == egl::NO_IMAGE_KHR {
            unsafe { (f.release)(ahb) };
            return Err(GlesError::MappingError);
        }
        let tex = self.import_egl_image(image, false, None)?;
        unsafe {
            self.gl.BindTexture(ffi::TEXTURE_2D, tex);
            self.gl
                .TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::CLAMP_TO_EDGE as i32);
            self.gl
                .TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::CLAMP_TO_EDGE as i32);
            if swap_rb {
                self.gl.TexParameteri(ffi::TEXTURE_2D, TEXTURE_SWIZZLE_R, GL_BLUE);
                self.gl.TexParameteri(ffi::TEXTURE_2D, TEXTURE_SWIZZLE_B, GL_RED);
            }
            self.gl.BindTexture(ffi::TEXTURE_2D, 0);
        }
        Ok(Slot {
            ahb,
            stride: real.stride,
            texture: Arc::new(GlesTextureInternal {
                texture: tex,
                sync: RwLock::default(),
                format: Some(ffi::RGBA8),
                has_alpha,
                is_external: false,
                y_inverted: false,
                size,
                egl_images: Some(vec![image]),
                destruction_callback_sender: self.destruction_callback_sender.clone(),
            }),
            seq: 0,
        })
    }

    /// The SHM buffer's pixels (`ptr` + `offset`, `stride` bytes a row) into the surface's next ring
    /// slot; `None` when this format or buffer can't go that way
    #[allow(clippy::too_many_arguments)]
    pub(super) fn import_shm_via_ahb(
        &mut self,
        rings: &AhbRings,
        ptr: *const u8,
        offset: usize,
        stride: usize,
        size: Size<i32, BufferCoord>,
        fourcc: Fourcc,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Option<GlesTexture> {
        ahb_format(fourcc)?;
        let f = ahb_fns()?;
        let id = self.context_id();
        let mut rings = rings.lock().ok()?;
        let at = match rings.iter().position(|(c, _)| *c == id) {
            Some(i) => i,
            None => {
                rings.push((id.clone(), AhbRing::default()));
                rings.len() - 1
            }
        };
        let ring = &mut rings[at].1;
        if ring.size != size || ring.fourcc != Some(fourcc) {
            *ring = AhbRing {
                size,
                fourcc: Some(fourcc),
                slots: (0..SLOTS).map(|_| None).collect(),
                ..Default::default()
            };
        }
        ring.seq += 1;
        let seq = ring.seq;
        let whole = Rectangle::from_size(size);
        let damage: Vec<_> = damage.iter().filter_map(|d| d.intersection(whole)).collect();
        ring.history.push_back((seq, damage));
        while ring.history.len() > SLOTS + 1 {
            ring.history.pop_front();
        }

        let index = (seq as usize) % SLOTS;
        if ring.slots[index].is_none() {
            match self.ahb_slot(size, fourcc) {
                Ok(slot) => ring.slots[index] = Some(slot),
                Err(_) => {
                    ring.seq -= 1;
                    ring.history.pop_back();
                    return None;
                }
            }
        }
        // what changed since this slot was last written: the damage of every commit after it
        // (everything, if one of them had no damage or isn't in the history any more)
        let last = ring.slots[index].as_ref()?.seq;
        let covered = last > 0 && ring.history.front().is_some_and(|(s, _)| *s <= last + 1);
        let regions: Vec<Rectangle<i32, BufferCoord>> = if covered
            && ring.history.iter().filter(|(s, _)| *s > last).all(|(_, d)| !d.is_empty())
        {
            merge(
                ring.history
                    .iter()
                    .filter(|(s, _)| *s > last)
                    .flat_map(|(_, d)| d.iter().copied())
                    .collect(),
            )
        } else {
            vec![whole]
        };

        let slot = ring.slots[index].as_mut()?;
        unsafe {
            self.egl.make_current().ok()?;
            // the GPU's reads of this slot (from an older frame) first
            slot.texture.sync.write().ok()?.wait_for_all(&self.gl);
            let mut dst: *mut c_void = std::ptr::null_mut();
            if (f.lock)(slot.ahb, USAGE_CPU_WRITE_RARELY, -1, std::ptr::null(), &mut dst) != 0
                || dst.is_null()
            {
                return None;
            }
            let dst = dst as *mut u8;
            let dst_stride = slot.stride as usize * 4;
            let src = ptr.add(offset);
            for r in &regions {
                let (x, w) = (r.loc.x as usize * 4, r.size.w as usize * 4);
                for y in r.loc.y as usize..(r.loc.y + r.size.h) as usize {
                    std::ptr::copy_nonoverlapping(src.add(y * stride + x), dst.add(y * dst_stride + x), w);
                }
            }
            (f.unlock)(slot.ahb, std::ptr::null_mut());
        }
        slot.seq = seq;
        Some(GlesTexture(slot.texture.clone()))
    }
}
