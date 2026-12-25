//! Safe runtime for one Gaudi2 device on SynapseAI: the [`Device`], [`DeviceBuffer`]s (HBM) and [`HostBuffer`]s
//! (pinned host memory), [`Stream`]s and [`Event`]s, and [`Graph`]s compiled into [`Recipe`]s.
//!
//! Every buffer and stream keeps its [`Device`] alive. Dropping a buffer first waits for the device to go
//! idle, so asynchronous work can never touch freed memory.

mod device;
mod dtype;
mod error;
mod graph;
mod memory;
mod recipe;
mod stream;
mod transfer;

pub use device::{Device, DeviceInfo, add_kernel_libraries, kernel_libraries};
pub use dtype::DType;
pub use error::{Error, Result};
pub use graph::{Graph, Section, TensorId, TensorSpec};
pub use memory::{DeviceBuffer, HostBuffer};
pub use recipe::{Binding, PreparedLaunch, Recipe};
pub use stream::{Event, Stream};
pub use transfer::Transfer;
