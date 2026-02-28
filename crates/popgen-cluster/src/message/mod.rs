//! Message protocol for cluster communication

mod protocol;

pub use protocol::{
    RegionAssignment, Request, Response, WorkerId, RegionId,
};
