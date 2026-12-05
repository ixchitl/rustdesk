mod item_data_provider;
mod paste_observer;
mod paste_task;
pub mod pasteboard_context;

pub use pasteboard_context::has_rustdesk_file_url_owner;

static PASTEBOARD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// NSPasteboard is not thread-safe: two threads refreshing its type cache at the same time
/// crash in `-[NSPasteboard _updateTypeCacheIfNeeded]`. RustDesk's own reads and writes of
/// the general pasteboard contents (arboard, writing the file-url provider item, ownership
/// checks) must hold this lock.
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
