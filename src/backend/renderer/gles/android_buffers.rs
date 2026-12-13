//! Android: window buffers the compositor lends its clients, sampled without a copy.
//!
//! Qualcomm's Android drivers import no Linux dma-buf (EGL refuses EGL_LINUX_DMA_BUF_EXT, Vulkan
//! has no dma-buf import), only AHardwareBuffers. So the compositor allocates a client's window
//! buffers as linear AHardwareBuffers and hands out their dma-bufs over a unix socket ([`serve`]);
//! the client (Mesa's WSI, patched) renders into them and attaches them as ordinary linux-dmabuf
//! buffers. A dma-buf the compositor recognises (its inode) is sampled through its AHardwareBuffer
//! ([`GlesRenderer::import_lent_dmabuf`]).
//!
//! The protocol: requests of four u32 (`op`, width, height, DRM fourcc); a reply of an i32 status,
//! a u32 row pitch in bytes and a u64 size, with the dma-buf as SCM_RIGHTS for `op` 2 (allocate);
//! `op` 1 only answers the row pitch a buffer of that size would have. `op` 3 comes with a sync
//! file (SCM_RIGHTS) and names a lent buffer by its dma-buf's inode (words 1 and 2): the GPU work
//! drawing the client's next commit of it, which the renderer's GPU waits for before sampling it
//! ([`take_fence`]), so the client doesn't wait itself; the reply is the status alone. A
//! connection's buffers are the compositor's until it closes (a swapchain keeps it open while it
//! lives).

use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::{Arc, Mutex, RwLock};

use super::{ffi, GlesError, GlesRenderer, GlesTexture, GlesTextureInternal};
use crate::backend::allocator::{dmabuf::Dmabuf, Buffer, Fourcc};
use crate::backend::egl::ffi::egl;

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

#[repr(C)]
struct NativeHandle {
    version: i32,
    num_fds: i32,
    num_ints: i32,
    data: [i32; 0],
}

struct Ahb {
    allocate: unsafe extern "C" fn(*const AHardwareBufferDesc, *mut *mut AHardwareBuffer) -> i32,
    describe: unsafe extern "C" fn(*const AHardwareBuffer, *mut AHardwareBufferDesc),
    release: unsafe extern "C" fn(*mut AHardwareBuffer),
    native_handle: unsafe extern "C" fn(*const AHardwareBuffer) -> *const NativeHandle,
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
            release: std::mem::transmute(sym(c"AHardwareBuffer_release")?),
            native_handle: std::mem::transmute(sym(c"AHardwareBuffer_getNativeHandle")?),
        })
    })
    .as_ref()
}

const USAGE_CPU_READ_RARELY: u64 = 2;
const USAGE_CPU_WRITE_RARELY: u64 = 2 << 4;
const USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;
const USAGE_GPU_COLOR_OUTPUT: u64 = 1 << 9;
const EGL_NATIVE_BUFFER_ANDROID: u32 = 0x3140;
const EGL_IMAGE_PRESERVED_KHR: i32 = 0x30D2;

/// The AHardwareBuffer format for a DRM format (BGRA as gralloc's HAL_PIXEL_FORMAT_BGRA_8888)
fn ahb_format(fourcc: u32) -> Option<u32> {
    match Fourcc::try_from(fourcc).ok()? {
        Fourcc::Abgr8888 => Some(1),
        Fourcc::Xbgr8888 => Some(2),
        Fourcc::Argb8888 | Fourcc::Xrgb8888 => Some(5),
        _ => None,
    }
}

struct Lent {
    ahb: *mut AHardwareBuffer,
    connection: u64,
    /// the GPU work of the client's latest commit of it, not waited for yet
    fence: Option<OwnedFd>,
}
// the pointer is only used under the registry's lock
unsafe impl Send for Lent {}

/// Lent buffers by their dma-buf's inode
fn registry() -> &'static Mutex<HashMap<u64, Lent>> {
    static REG: std::sync::OnceLock<Mutex<HashMap<u64, Lent>>> = std::sync::OnceLock::new();
    REG.get_or_init(Default::default)
}

fn inode(fd: RawFd) -> Option<u64> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some(st.st_ino as u64)
}

/// The fence of a lent buffer's latest commit, once (the renderer waits for it before sampling)
pub(super) fn take_fence(dmabuf: &Dmabuf) -> Option<OwnedFd> {
    let fd = dmabuf.handles().next()?;
    let ino = inode(fd.as_raw_fd())?;
    registry().lock().ok()?.get_mut(&ino)?.fence.take()
}

/// A copy of the fence of a lent buffer's latest commit, left in place for the renderer: for
/// reading the buffer on the CPU once the client's GPU has drawn it (window forwarding)
pub fn pending_fence(dmabuf: &Dmabuf) -> Option<OwnedFd> {
    let fd = dmabuf.handles().next()?;
    let ino = inode(fd.as_raw_fd())?;
    registry().lock().ok()?.get(&ino)?.fence.as_ref()?.try_clone().ok()
}

/// Whether a dma-buf is one the compositor lent (sampled in place, never stale)
pub fn is_lent(dmabuf: &Dmabuf) -> bool {
    let Some(fd) = dmabuf.handles().next() else {
        return false;
    };
    inode(fd.as_raw_fd()).is_some_and(|i| registry().lock().map(|r| r.contains_key(&i)).unwrap_or(false))
}

fn allocate(width: u32, height: u32, fourcc: u32) -> Option<(*mut AHardwareBuffer, u32)> {
    let f = ahb_fns()?;
    let desc = AHardwareBufferDesc {
        width,
        height,
        layers: 1,
        format: ahb_format(fourcc)?,
        // (CPU usage keeps gralloc from compressing it: the client writes it linearly)
        usage: USAGE_GPU_SAMPLED_IMAGE | USAGE_GPU_COLOR_OUTPUT | USAGE_CPU_READ_RARELY | USAGE_CPU_WRITE_RARELY,
        stride: 0,
        rfu0: 0,
        rfu1: 0,
    };
    let mut ahb = std::ptr::null_mut();
    if unsafe { (f.allocate)(&desc, &mut ahb) } != 0 || ahb.is_null() {
        return None;
    }
    let mut real = AHardwareBufferDesc { stride: 0, ..desc };
    unsafe { (f.describe)(ahb, &mut real) };
    Some((ahb, real.stride * 4))
}

fn release(ahb: *mut AHardwareBuffer) {
    if let Some(f) = ahb_fns() {
        unsafe { (f.release)(ahb) };
    }
}

fn reply(stream: &UnixStream, status: i32, pitch: u32, size: u64, fd: Option<RawFd>) -> std::io::Result<()> {
    let mut msg = [0u8; 16];
    msg[0..4].copy_from_slice(&status.to_le_bytes());
    msg[4..8].copy_from_slice(&pitch.to_le_bytes());
    msg[8..16].copy_from_slice(&size.to_le_bytes());
    let Some(fd) = fd else {
        return (&*stream).write_all(&msg);
    };
    unsafe {
        let mut iov = libc::iovec {
            iov_base: msg.as_mut_ptr() as *mut c_void,
            iov_len: msg.len(),
        };
        let mut cbuf = [0u8; 64];
        let mut hdr: libc::msghdr = std::mem::zeroed();
        hdr.msg_iov = &mut iov;
        hdr.msg_iovlen = 1;
        hdr.msg_control = cbuf.as_mut_ptr() as *mut c_void;
        hdr.msg_controllen = libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) as _;
        let cm = libc::CMSG_FIRSTHDR(&hdr);
        (*cm).cmsg_level = libc::SOL_SOCKET;
        (*cm).cmsg_type = libc::SCM_RIGHTS;
        (*cm).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
        std::ptr::write_unaligned(libc::CMSG_DATA(cm) as *mut RawFd, fd);
        if libc::sendmsg(stream.as_raw_fd(), &hdr, libc::MSG_NOSIGNAL) < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// A request, with the fd it came with
fn receive(stream: &UnixStream, req: &mut [u8; 16]) -> Option<Option<OwnedFd>> {
    let mut got = 0usize;
    let mut fd = None;
    while got < req.len() {
        let mut iov = libc::iovec {
            iov_base: req[got..].as_mut_ptr() as *mut c_void,
            iov_len: req.len() - got,
        };
        let mut cbuf = [0u8; 64];
        let mut hdr: libc::msghdr = unsafe { std::mem::zeroed() };
        hdr.msg_iov = &mut iov;
        hdr.msg_iovlen = 1;
        hdr.msg_control = cbuf.as_mut_ptr() as *mut c_void;
        hdr.msg_controllen = cbuf.len() as _;
        let n = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut hdr, libc::MSG_CMSG_CLOEXEC) };
        if n <= 0 {
            if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
        unsafe {
            let mut cm = libc::CMSG_FIRSTHDR(&hdr);
            while !cm.is_null() {
                if (*cm).cmsg_level == libc::SOL_SOCKET && (*cm).cmsg_type == libc::SCM_RIGHTS {
                    let raw = std::ptr::read_unaligned(libc::CMSG_DATA(cm) as *const RawFd);
                    fd = Some(OwnedFd::from_raw_fd(raw));
                }
                cm = libc::CMSG_NXTHDR(&hdr, cm);
            }
        }
        got += n as usize;
    }
    Some(fd)
}

fn client(stream: UnixStream, connection: u64) {
    let mut req = [0u8; 16];
    while let Some(fd) = receive(&stream, &mut req) {
        let word = |i: usize| u32::from_le_bytes(req[i * 4..i * 4 + 4].try_into().unwrap());
        let (op, width, height, fourcc) = (word(0), word(1), word(2), word(3));
        if op == 3 {
            let ino = word(1) as u64 | (word(2) as u64) << 32;
            let known = fd.is_some()
                && registry()
                    .lock()
                    .ok()
                    .and_then(|mut reg| reg.get_mut(&ino).map(|lent| lent.fence = fd))
                    .is_some();
            if reply(&stream, if known { 0 } else { -1 }, 0, 0, None).is_err() {
                break;
            }
            continue;
        }
        let ok = (1..=16384).contains(&width) && (1..=16384).contains(&height);
        let Some((ahb, pitch)) = ok.then(|| allocate(width, height, fourcc)).flatten() else {
            if reply(&stream, -1, 0, 0, None).is_err() {
                break;
            }
            continue;
        };
        let size = pitch as u64 * height as u64;
        if op != 2 {
            release(ahb);
            if reply(&stream, 0, pitch, size, None).is_err() {
                break;
            }
            continue;
        }
        let handle = ahb_fns().map(|f| unsafe { (f.native_handle)(ahb) }).unwrap_or(std::ptr::null());
        let fd = (!handle.is_null() && unsafe { (*handle).num_fds } >= 1)
            .then(|| unsafe { *(*handle).data.as_ptr() })
            .map(|fd| unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) })
            .filter(|fd| *fd >= 0)
            .map(|fd| unsafe { OwnedFd::from_raw_fd(fd) });
        let Some((fd, ino)) = fd.and_then(|fd| inode(fd.as_raw_fd()).map(|i| (fd, i))) else {
            release(ahb);
            if reply(&stream, -1, 0, 0, None).is_err() {
                break;
            }
            continue;
        };
        if let Ok(mut reg) = registry().lock() {
            if let Some(old) = reg.insert(ino, Lent { ahb, connection, fence: None }) {
                release(old.ahb);
            }
        }
        if reply(&stream, 0, pitch, size, Some(fd.as_raw_fd())).is_err() {
            break;
        }
    }
    // the swapchain is gone: its buffers aren't lent any more (textures keep their own references)
    if let Ok(mut reg) = registry().lock() {
        reg.retain(|_, lent| {
            if lent.connection == connection {
                release(lent.ahb);
                false
            } else {
                true
            }
        });
    }
}

/// Lends window buffers on a unix socket at `path` (made accessible to every user, as the Wayland
/// socket is). Returns at once; a thread serves the socket.
pub fn serve(path: &std::path::Path) -> std::io::Result<()> {
    ahb_fns().ok_or_else(|| std::io::Error::other("no AHardwareBuffer"))?;
    let _ = std::fs::remove_file(path);
    let listener = UnixListener::bind(path)?;
    std::thread::Builder::new().name("buffer-lender".into()).spawn(move || {
        let mut next = 0u64;
        for stream in listener.incoming().flatten() {
            next += 1;
            let connection = next;
            let _ = std::thread::Builder::new()
                .name("buffer-lender-client".into())
                .spawn(move || client(stream, connection));
        }
    })?;
    Ok(())
}

impl GlesRenderer {
    /// A dma-buf the compositor lent, as a texture of its AHardwareBuffer (no copy); `None` when
    /// it isn't one
    pub(super) fn import_lent_dmabuf(&mut self, buffer: &Dmabuf) -> Option<Result<GlesTexture, GlesError>> {
        let fd = buffer.handles().next()?;
        let ino = inode(fd.as_raw_fd())?;
        let reg = registry().lock().ok()?;
        let lent = reg.get(&ino)?;
        type GetClientBuffer = unsafe extern "C" fn(*const AHardwareBuffer) -> *const c_void;
        let image = unsafe {
            if let Err(err) = self.egl.make_current() {
                return Some(Err(err.into()));
            }
            let get = crate::backend::egl::get_proc_address("eglGetNativeClientBufferANDROID");
            if get.is_null() {
                return Some(Err(GlesError::MappingError));
            }
            let get: GetClientBuffer = std::mem::transmute(get);
            let attribs = [EGL_IMAGE_PRESERVED_KHR, egl::TRUE as i32, egl::NONE as i32];
            egl::CreateImageKHR(
                self.egl.display().get_display_handle().handle,
                egl::NO_CONTEXT,
                EGL_NATIVE_BUFFER_ANDROID,
                get(lent.ahb) as egl::types::EGLClientBuffer,
                attribs.as_ptr(),
            )
        };
        drop(reg);
        if image == egl::NO_IMAGE_KHR {
            return Some(Err(GlesError::MappingError));
        }
        let tex = match self.import_egl_image(image, false, None) {
            Ok(tex) => tex,
            Err(err) => return Some(Err(err)),
        };
        unsafe {
            self.gl.BindTexture(ffi::TEXTURE_2D, tex);
            self.gl
                .TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::CLAMP_TO_EDGE as i32);
            self.gl
                .TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::CLAMP_TO_EDGE as i32);
            self.gl.BindTexture(ffi::TEXTURE_2D, 0);
        }
        let code = buffer.format().code;
        Some(Ok(GlesTexture(Arc::new(GlesTextureInternal {
            texture: tex,
            sync: RwLock::default(),
            format: Some(ffi::RGBA8),
            has_alpha: matches!(code, Fourcc::Argb8888 | Fourcc::Abgr8888),
            is_external: false,
            y_inverted: buffer.y_inverted(),
            size: buffer.size(),
            egl_images: Some(vec![image]),
            destruction_callback_sender: self.destruction_callback_sender.clone(),
        }))))
    }
}
