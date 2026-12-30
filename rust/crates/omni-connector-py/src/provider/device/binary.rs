// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Bind a pinned file to its live loader mappings, including on overlayfs.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::Path;

pub(super) fn proc_bytes<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
    Ok(py
        .import("pathlib")?
        .getattr("Path")?
        .call1((name,))?
        .call_method0("read_bytes")?
        .cast_into()?)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    major: u64,
    minor: u64,
    inode: u64,
}

fn invalid() -> PyErr {
    PyValueError::new_err("unqualified native extension or mapped dependency")
}

struct Segment<'a> {
    address: (usize, usize),
    mode: &'a str,
    offset: usize,
    identity: Identity,
}

fn segments<'a>(maps: &'a [u8], path: &Path) -> PyResult<Vec<Segment<'a>>> {
    let name = path.as_os_str().as_encoded_bytes();
    let mut out = Vec::new();
    for line in maps.split(|&v| v == b'\n') {
        if line
            .strip_suffix(b" (deleted)")
            .is_some_and(|p| p.ends_with(name))
        {
            return Err(invalid());
        }
        let Some(prefix) = line.strip_suffix(name) else {
            continue;
        };
        let mut fields = std::str::from_utf8(prefix)
            .map_err(|_| invalid())?
            .split_ascii_whitespace();
        let (left, right) = fields
            .next()
            .and_then(|s| s.split_once('-'))
            .ok_or_else(invalid)?;
        let mode = fields.next().ok_or_else(invalid)?;
        let offset = fields.next().ok_or_else(invalid)?;
        let (major, minor) = fields
            .next()
            .and_then(|s| s.split_once(':'))
            .ok_or_else(invalid)?;
        let inode = fields
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(invalid)?;
        let hex = |s: &str| usize::from_str_radix(s, 16).map_err(|_| invalid());
        let address = (hex(left)?, hex(right)?);
        if inode == 0 || fields.next().is_some() || address.0 >= address.1 {
            return Err(invalid());
        }
        out.push(Segment {
            address,
            mode,
            offset: hex(offset)?,
            identity: Identity {
                major: hex(major)? as u64,
                minor: hex(minor)? as u64,
                inode,
            },
        });
    }
    Ok(out)
}

fn loaded(maps: &[u8], path: &Path) -> PyResult<Identity> {
    let prior = segments(maps, path)?;
    let identity = prior
        .iter()
        .find(|s| s.mode == "r-xp")
        .ok_or_else(invalid)?
        .identity;
    if prior.iter().any(|s| s.identity != identity) {
        return Err(invalid());
    }
    Ok(identity)
}

// A container's fstat device can differ from its backing VMAs. Compare
// the loader mappings against a new read-only VMA of the descriptor we
// hash. The buffer address is used only to select the kernel map line.
// No pointer is dereferenced and no mapped value is exposed to callers.
fn probe(py: Python<'_>, path: &Path, fd: i32, expected: Identity) -> PyResult<()> {
    let module = py.import("mmap")?;
    let page = module.getattr("PAGESIZE")?.extract::<usize>()?;
    let mapping = module.call_method1(
        "mmap",
        (
            fd,
            page,
            module.getattr("MAP_PRIVATE")?,
            module.getattr("PROT_READ")?,
        ),
    )?;
    let result = (|| -> PyResult<()> {
        let view = pyo3::buffer::PyBuffer::<u8>::get(&mapping)?;
        if !view.readonly() || view.len_bytes() != page {
            return Err(invalid());
        }
        let start = view.buf_ptr() as usize;
        let end = start.checked_add(page).ok_or_else(invalid)?;
        let active = proc_bytes(py, "/proc/self/maps")?;
        let entries = segments(active.as_bytes(), path)?;
        let mut matches = entries
            .iter()
            .filter(|s| s.address.0 <= start && start < s.address.1);
        let segment = matches.next().ok_or_else(invalid)?;
        if matches.next().is_some()
            || segment.address != (start, end)
            || segment.mode != "r--p"
            || segment.offset != 0
            || segment.identity != expected
        {
            return Err(invalid());
        }
        Ok(())
    })();
    mapping.call_method0("close")?;
    result
}

fn stamp(os: &Bound<'_, PyModule>, fd: i32) -> PyResult<[u64; 5]> {
    let stat = os.call_method1("fstat", (fd,))?;
    if stat.getattr("st_mode")?.extract::<u64>()? & 0o170000 != 0o100000
        || stat.getattr("st_size")?.extract::<u64>()? == 0
        || os.call_method1("get_inheritable", (fd,))?.is_truthy()?
    {
        return Err(invalid());
    }
    let mut values = [0; 5];
    for (slot, key) in
        values
            .iter_mut()
            .zip(["st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"])
    {
        *slot = stat.getattr(key)?.extract()?;
    }
    Ok(values)
}

pub(super) fn mapped(py: Python<'_>, maps: &[u8], path: &Path, expected: &str) -> PyResult<()> {
    let target = loaded(maps, path)?;
    let file = py.import("io")?.call_method1("open", (path, "rb"))?;
    let result = (|| -> PyResult<()> {
        let os = py.import("os")?;
        let fd = file.call_method0("fileno")?.extract::<i32>()?;
        let before = stamp(&os, fd)?;
        probe(py, path, fd, target)?;
        let digest = py
            .import("hashlib")?
            .call_method1("file_digest", (&file, "sha256"))?;
        if digest.call_method0("hexdigest")?.extract::<&str>()? != expected
            || stamp(&os, fd)? != before
        {
            return Err(invalid());
        }
        Ok(())
    })();
    file.call_method0("close")?;
    result
}
