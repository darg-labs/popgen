//! Write-ahead log for crash recovery

mod entry;
mod log;

pub use entry::WalEntry;
pub use log::WriteAheadLog;
