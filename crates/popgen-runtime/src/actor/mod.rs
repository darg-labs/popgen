//! Actor module - agent actors with inbox-based message passing

mod agent;
pub mod dyadic;
mod handle;
mod inbox;
mod pool;

pub use agent::AgentActor;
pub use dyadic::{DyadicEntry, DyadicHistory};
pub use handle::AgentHandle;
pub use inbox::{
    AgentBriefState, AgentFullState, AgentMessage, InboxReceiver, InboxSender,
    MutationCommand, QueryKind, QueryResponse, create_inbox,
};
pub use pool::AgentPool;
