// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Registered memory is never identified by an offset alone. A lease
//! pins its extent until all owners of that exact allocation are gone.

mod arena;
mod book;
mod packet;
mod realm;

pub use arena::{Arena, Lease, Occupancy, GUARD, PAGE};
pub use book::{Activity, Completion, Dispatch, Job, Publication, Transfers};
pub use packet::{Offer, Operation, Protocol, Region, Request, Status};
pub use realm::{Realm, Rights};
