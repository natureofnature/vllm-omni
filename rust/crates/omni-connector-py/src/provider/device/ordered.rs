// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The ordered runtime reserves capacity without Python. A worker then
//! prepares an immutable frame before taking its single publication grant.

use super::Registered;
use super::{nixl, push, read};
use omni_connector_runtime::control::transfer::Publication;
use omni_connector_runtime::transport::{Error, ReceivePermit, SendPermit};
use pyo3::prelude::*;
use std::sync::Arc;
use std::time::Duration;

pub(in crate::provider) struct Dispatch {
    pub permit: Arc<SendPermit>,
    pub begin: Box<dyn Fn() -> Result<(), Error> + Sync + Send>,
    pub committed: Box<dyn Fn() + Sync + Send>,
}

pub(in crate::provider) enum Frame {
    Nixl(nixl::Frame),
    Read(omni_connector_runtime::control::read::Reservation),
    Paired(Publication),
}

#[derive(Clone)]
pub(in crate::provider) enum Device {
    Nixl(Arc<nixl::Nixl>),
    Read(Arc<read::ReadEndpoint>),
    Paired {
        owner: Arc<push::Push>,
        sending: bool,
    },
}

impl Device {
    pub fn retained(&self) -> bool {
        matches!(self, Self::Read(owner) if owner.retained())
    }
    pub fn needs_callback(&self) -> bool {
        matches!(self, Self::Paired { sending: true, .. })
    }

    pub fn ready(&self) -> bool {
        match self {
            Self::Nixl(owner) => owner.ready(),
            Self::Read(owner) => owner.ready(),
            Self::Paired { owner, sending } => owner.ready(*sending),
        }
    }

    pub fn unavailable(&self) -> bool {
        match self {
            Self::Nixl(owner) => owner.unavailable(),
            Self::Read(owner) => owner.unavailable(),
            Self::Paired { owner, .. } => owner.unavailable(),
        }
    }

    pub fn bound(&self) -> Option<(&str, u16, &str)> {
        match self {
            Self::Nixl(owner) => owner.bound(),
            Self::Read(owner) => owner.bound(),
            Self::Paired { owner, .. } => Some(owner.bound()),
        }
    }

    pub fn add_metrics(
        &self,
        py: Python<'_>,
        report: &Bound<'_, pyo3::types::PyDict>,
    ) -> PyResult<()> {
        let details = pyo3::types::PyDict::new(py);
        match self {
            Self::Paired { owner, .. } => owner.health(py, &details)?,
            Self::Read(owner) => owner.health(py, &details)?,
            Self::Nixl(_) => return Ok(()),
        }
        report.set_item("transfer", details)
    }

    pub fn authorize(&self, py: Python<'_>, host: String, port: u16, epoch: &str) -> PyResult<()> {
        match self {
            Self::Nixl(owner) => owner.authorize(py, host, port, epoch),
            Self::Read(owner) => owner.authorize(py, &host, port, epoch),
            Self::Paired { owner, sending } => owner.authorize(py, *sending, &host, port, epoch),
        }
    }

    pub fn reserve_frame(
        &self,
        key: &str,
        size: usize,
        stream: &str,
        generation: u64,
    ) -> Result<Frame, Error> {
        match self {
            Self::Nixl(owner) => owner
                .reserve_frame(key, size, stream, generation)
                .map(Frame::Nixl),
            Self::Read(owner) => owner
                .reserve_frame(key, size, stream, generation)
                .map(Frame::Read),
            Self::Paired {
                owner,
                sending: true,
            } => owner
                .reserve_frame(key, size, stream, generation)
                .map(Frame::Paired),
            _ => Err(Error::Permanent(std::io::Error::other(
                "wrong paired publication direction",
            ))),
        }
    }

    pub fn send_frame(
        &self,
        py: Python<'_>,
        key: &str,
        bytes: &[u8],
        frame: Frame,
        deadline: Duration,
        dispatch: Dispatch,
    ) -> Result<Vec<u8>, Error> {
        match (self, frame) {
            (Self::Nixl(owner), Frame::Nixl(reserved)) => {
                owner.send_frame(py, key, bytes, reserved, deadline, dispatch)
            }
            (Self::Read(owner), Frame::Read(reserved)) => {
                owner.send_frame(py, bytes, reserved, deadline, dispatch)
            }
            (
                Self::Paired {
                    owner,
                    sending: true,
                },
                Frame::Paired(reserved),
            ) => owner.send_frame(py, bytes, reserved, deadline, dispatch),
            _ => Err(Error::Permanent(std::io::Error::other(
                "wrong device reservation",
            ))),
        }
    }

    pub fn receive_frame(
        &self,
        py: Python<'_>,
        key: &str,
        expected: Option<usize>,
        deadline: Duration,
        permit: ReceivePermit,
    ) -> Result<Vec<u8>, Error> {
        match self {
            Self::Nixl(owner) => owner.receive_frame(py, key, expected, deadline, permit),
            Self::Read(owner) => owner.receive_frame(py, key, expected, deadline, permit),
            Self::Paired {
                owner,
                sending: false,
            } => owner.receive_frame(py, key, expected, deadline, permit),
            _ => Err(Error::Permanent(std::io::Error::other(
                "wrong paired receive direction",
            ))),
        }
    }

    pub fn retire_stream(&self, stream: &str, generation: u64) -> usize {
        match self {
            Self::Nixl(owner) => owner.retire_stream(stream, generation),
            Self::Read(owner) => owner.retire_stream(stream, generation),
            Self::Paired {
                owner,
                sending: true,
            } => owner.retire_stream(stream, generation),
            Self::Paired { sending: false, .. } => 0,
        }
    }

    pub fn stop(&self) {
        match self {
            Self::Nixl(owner) => owner.stop(),
            Self::Read(owner) => owner.stop(),
            Self::Paired { owner, .. } => owner.stop(),
        }
    }

    pub fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        match self {
            Self::Nixl(owner) => owner.drain(py, budget),
            Self::Read(owner) => owner.drain(py, budget),
            Self::Paired { owner, .. } => owner.drain(py, budget),
        }
    }
}
