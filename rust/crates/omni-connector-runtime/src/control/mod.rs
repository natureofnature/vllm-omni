// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native request/reply control for registered-memory providers. Limits
//! apply to individual frames and queued messages per peer. This is a
//! trusted cluster protocol, not an aggregate network memory quota.
//! The router owns its socket and never attaches to the interpreter.

#![forbid(unsafe_code)]

mod lease;
mod metadata;
pub mod read;
mod socket;
pub mod transfer;
mod wire;

pub use lease::{Book, Charge, Limits, Usage, LEGACY_HISTORY};
pub use socket::{address, Channel, Listener};
pub use wire::{identifier, Discovery, Query, ACK, MAX_METADATA, NOT_FOUND};
