#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(not(debug_assertions))]
use hbb_common::{config::Config, log};
#[cfg(not(debug_assertions))]
use std::process::exit;

#[cfg(not(debug_assertions))]
static mut GLOBAL_CALLBACK: Option<Box<dyn Fn()>> = None;

#[cfg(not(debug_assertions))]
#[cfg_attr(target_os = "macos", allow(dead_code))]
extern "C" fn breakdown_signal_handler(sig: i32) {
    let mut stack = vec![];
    backtrace::trace(|frame| {
        backtrace::resolve_frame(frame, |symbol| {
            if let Some(name) = symbol.name() {
                stack.push(name.to_string());
            }
        });
        true // keep going to the next frame
    });
    let mut info = String::default();
    if stack.iter().any(|s| {
        s.contains(&"nouveau_pushbuf_kick")
            || s.to_lowercase().contains("nvidia")
            || s.contains("gdk_window_end_draw_frame")
            || s.contains("glGetString")
    }) {
        Config::set_option("allow-always-software-render".to_string(), "Y".to_string());
        info = "Always use software rendering will be set.".to_string();
        log::info!("{}", info);
    }
    if stack.iter().any(|s| {
        s.to_lowercase().contains("nvidia")
            || s.to_lowercase().contains("amf")
            || s.to_lowercase().contains("mfx")
            || s.contains("cuProfilerStop")
    }) {
        Config::set_option("enable-hwcodec".to_string(), "N".to_string());
        info = "Perhaps hwcodec causing the crash, disable it first".to_string();
        log::info!("{}", info);
    }
    log::error!(
        "Got signal {} and exit. stack:\n{}",
        sig,
        stack.join("\n").to_string()
    );
    if !info.is_empty() {
        #[cfg(target_os = "linux")]
        linux::system_message(
            "RustDesk",
            &format!("Got signal {} and exit.{}", sig, info),
            true,
        )
        .ok();
    }
    unsafe {
        #[allow(static_mut_refs)]
        if let Some(callback) = &GLOBAL_CALLBACK {
            callback()
        }
    }
    exit(0);
}

/// macOS: log the fault address and every frame as `image+offset` (resolvable with
/// `atos` even when names are missing), run the callback under a watchdog, then return.
/// `SA_RESETHAND` has restored the default action, so the faulting instruction runs
/// again and the kernel ends the process: ReportCrash writes a full report and the
/// non-zero exit lets launchd (KeepAlive with SuccessfulExit=false) restart --server.
/// Raising the signal from inside the handler does not work: it is blocked there, so
/// it stays pending and a following `exit(0)` looks like a clean exit to launchd.
#[cfg(all(not(debug_assertions), target_os = "macos"))]
extern "C" fn breakdown_sigaction_handler(
    sig: i32,
    info: *mut libc::siginfo_t,
    _ctx: *mut libc::c_void,
) {
    let fault_addr = if info.is_null() {
        0
    } else {
        unsafe { (*info).si_addr as usize }
    };
    let mut stack = vec![];
    backtrace::trace(|frame| {
        let ip = frame.ip() as usize;
        let mut line = format!("{:#x}", ip);
        unsafe {
            let mut dl: libc::Dl_info = std::mem::zeroed();
            if libc::dladdr(ip as *const libc::c_void, &mut dl) != 0 && !dl.dli_fname.is_null() {
                let image = std::ffi::CStr::from_ptr(dl.dli_fname).to_string_lossy();
                let image = image.rsplit('/').next().unwrap_or_default().to_owned();
                line = format!("{}+{:#x}", image, ip.wrapping_sub(dl.dli_fbase as usize));
            }
        }
        backtrace::resolve_frame(frame, |symbol| {
            if let Some(name) = symbol.name() {
                line.push(' ');
                line.push_str(&name.to_string());
            }
        });
        stack.push(line);
        true
    });
    log::error!(
        "Got signal {} at address {:#x}, handing over to the system crash reporter. stack:\n{}",
        sig,
        fault_addr,
        stack.join("\n")
    );
    unsafe {
        // The callback posts CGEvents, which is not async-signal-safe. If it hangs, the
        // default SIGALRM action still ends the process with a failure status.
        libc::alarm(3);
        #[allow(static_mut_refs)]
        if let Some(callback) = &GLOBAL_CALLBACK {
            callback()
        }
        libc::alarm(0);
    }
}

#[cfg(not(debug_assertions))]
pub fn register_breakdown_handler<T>(callback: T)
where
    T: Fn() + 'static,
{
    unsafe {
        GLOBAL_CALLBACK = Some(Box::new(callback));
        #[cfg(target_os = "macos")]
        for sig in [libc::SIGSEGV, libc::SIGBUS] {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = breakdown_sigaction_handler as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_RESETHAND;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
        #[cfg(not(target_os = "macos"))]
        libc::signal(libc::SIGSEGV, breakdown_signal_handler as _);
    }
}
