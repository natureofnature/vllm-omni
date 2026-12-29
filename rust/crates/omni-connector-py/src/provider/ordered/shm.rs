// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The direct Runtime::new path shares one SHM backend for both directions.
//! Record the effective settings once without changing its event loop.

use super::{report, Identity, Route};
use crate::policy::StageRoute;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(Default)]
pub(crate) struct DirectShm(Vec<Route>);

impl DirectShm {
    pub fn new(route: &StageRoute, scope: &str, atomic: bool) -> Self {
        let edges = [("inbound", route.inbound()), ("outbound", route.outbound())];
        Self(
            edges
                .into_iter()
                .filter_map(|(direction, edge)| {
                    let (source, target) = edge?;
                    Some(Route {
                        source,
                        target,
                        #[cfg(feature = "control-zmq")]
                        scope: scope.to_owned(),
                        direction,
                        identity: Identity::shared_memory(source, target, scope, atomic, true),
                        name: "SharedMemoryConnector".to_owned(),
                        atomic,
                        lane: None,
                    })
                })
                .collect(),
        )
    }

    pub fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        report(py, &self.0)
    }
}
