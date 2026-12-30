// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Experimental Linux CPU benchmark profile. Exact artifact and launch
//! checks identify a qualified build, not a negotiated TCP version. The
//! pinned binding exposes no transport-version getter.

use super::super::binary::{mapped, proc_bytes};
use omni_connector_runtime::control::transfer::Protocol;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const DEPENDENCIES: &[(&str, &str)] = &[
    (
        "mooncake/libasio.so",
        "0622c80bcf2a065337f0ca222a550c7dd3b98b3636c38be02304a22195ff68b3",
    ),
    (
        "mooncake/libetcd_wrapper.so",
        "879bbbb89352f724c382211306bd4b80afa305d023db5c05103d6c23d82a8fc1",
    ),
    (
        "mooncake_transfer_engine.libs/libgflags-8aee0f6c.so.2.1.2",
        "6f3a4e124ad1a85cafbacac893322933f39256e2e626f7721980d4654c63f166",
    ),
    (
        "mooncake_transfer_engine.libs/libglog-6ed04f2c.so.0.0.0",
        "92e900f57aebe5978ffcd5fb4cb01bcf4ef46b55b2aa7d284df14ef8c2ff42ef",
    ),
    (
        "mooncake_transfer_engine.libs/libjsoncpp-4b349785.so.1.8.4",
        "b41bff01b044a40d169111ab62aca6c7c6e312b756f4b2fd8f51c594e41d70ab",
    ),
    (
        "mooncake_transfer_engine.libs/libyaml-cpp-2ec4b324.so.0.7.0",
        "cdc2da7b8b5ba62764a09d9a8bd2b9588c273995fc37470ac9194b0cf2543b9a",
    ),
];

fn launch(py: Python<'_>) -> PyResult<()> {
    let initial = proc_bytes(py, "/proc/self/environ")?;
    let mut forced = false;
    for entry in initial.as_bytes().split(|&c| c == 0) {
        if entry == b"MC_FORCE_TCP=1" {
            forced = true;
        } else if entry.starts_with(b"MC_FORCE_TCP=")
            || entry.starts_with(b"MC_USE_TENT=")
            || (entry.starts_with(b"MC_TCP_PROTO=") && entry != b"MC_TCP_PROTO=2")
        {
            return Err(PyValueError::new_err(
                "incompatible Mooncake launch environment",
            ));
        }
    }
    if !forced {
        return Err(PyValueError::new_err(
            "MC_FORCE_TCP=1 must be set before process launch",
        ));
    }
    Ok(())
}

struct Loading;
static LOADING: AtomicBool = AtomicBool::new(false);

impl Drop for Loading {
    fn drop(&mut self) {
        LOADING.store(false, Ordering::Release);
    }
}

/// The SDK offers no API for detecting a pre-existing engine. Require a
/// fresh rank and own its first mapping. Even a preloaded Python binding
/// alone cannot safely be distinguished from an existing engine.
pub(super) fn import(py: Python<'_>, protocol: Protocol) -> PyResult<Bound<'_, PyModule>> {
    launch(py)?;
    if LOADING.swap(true, Ordering::AcqRel) {
        return Err(PyValueError::new_err(
            "only one Mooncake transfer engine per rank",
        ));
    }
    let _loading = Loading;
    let before = proc_bytes(py, "/proc/self/maps")?;
    if before
        .as_bytes()
        .windows(b"/mooncake/engine.so".len())
        .any(|s| s == b"/mooncake/engine.so")
    {
        return Err(PyValueError::new_err(
            "Mooncake transfer requires a fresh supervised rank",
        ));
    }
    let module = py.import("mooncake.engine")?;
    let entry = module
        .getattr("__file__")?
        .extract::<std::path::PathBuf>()?
        .canonicalize()?;
    let root = entry
        .parent()
        .and_then(Path::parent)
        .filter(|root| root.join("mooncake/engine.so") == entry)
        .ok_or_else(|| PyValueError::new_err("unexpected Mooncake extension layout"))?;
    let maps = proc_bytes(py, "/proc/self/maps")?;
    let verify = |path: &Path, hash: &str| {
        mapped(py, maps.as_bytes(), path, hash).map_err(|_| {
            PyValueError::new_err("unqualified Mooncake extension or mapped dependency")
        })
    };
    verify(&entry, protocol.sdk_sha256())?;
    for &(file, expected) in DEPENDENCIES {
        verify(&root.join(file), expected)?;
    }
    Ok(module)
}
