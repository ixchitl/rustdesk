mod item_data_provider;
mod paste_observer;
mod paste_task;
pub mod pasteboard_context;

pub use pasteboard_context::has_rustdesk_file_url_owner;

// NSPasteboard is not thread-safe. Every in-process read/write of the general pasteboard
// (arboard, file-url provider items, ownership checks) must hold this lock.
static PASTEBOARD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn lock_pasteboard() -> std::sync::MutexGuard<'static, ()> {
    PASTEBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn should_handle_msg(msg: &crate::ClipboardFile) -> bool {
    matches!(
        msg,
        crate::ClipboardFile::FormatList { .. }
            | crate::ClipboardFile::FormatDataResponse { .. }
            | crate::ClipboardFile::FileContentsResponse { .. }
            | crate::ClipboardFile::TryEmpty
    )
}
