// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordinary connector endpoints. MRv2 keeps its dedicated ordered endpoint.
//! A short owner lock leases the selected provider. No Python call, SDK call,
//! blocking wait or provider destruction occurs under that lock.

#[cfg(feature = "control-zmq")]
mod device;
pub(crate) mod ordered;
mod shm;
mod spec;
mod store;

use crate::{codec, parse_deadline};
pub(crate) use omni_connector_runtime::kv::lease::ReadLease;
use omni_connector_shm::ShmBackend;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use sha2::{Digest, Sha256};
pub(crate) use spec::{is_device_read, resolve_native_spec};
use spec::{Kind, Spec};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
pub(crate) use store::Limits as StoreLimits;

pub(crate) type Put = (bool, usize, Option<Py<PyDict>>);
pub(crate) type Get = Option<(Py<PyAny>, usize)>;

#[derive(Clone)]
pub(crate) enum CachePublication {
    Shm(omni_connector_shm::CacheTicket),
    Key(String),
    Retained,
    #[cfg(feature = "control-zmq")]
    Offer(omni_connector_runtime::control::transfer::Offer),
}

/// Name a frame on a validated ordered edge, including the handoff to
/// non-worker consumers. SHM already namespaces keys by deployment.
pub(crate) fn physical_key(
    name: &str,
    scope: &str,
    wire: &str,
    from: u32,
    to: u32,
) -> Result<String, &'static str> {
    let separator = match name {
        "SharedMemoryConnector" => return Ok(wire.to_owned()),
        "YuanrongConnector" => ':',
        "MooncakeStoreConnector" => '@',
        #[cfg(feature = "control-zmq")]
        "NixlConnector"
        | "MooncakeTransferEngineConnector"
        | "MoriTransferEngineConnector"
        | "YuanrongTransferEngineConnector" => '@',
        _ => return Err("unsupported ordered provider key format"),
    };
    let mut hash = Sha256::new();
    hash.update((scope.len() as u64).to_le_bytes());
    hash.update(scope.as_bytes());
    hash.update(wire.as_bytes());
    Ok(format!("omni_{:x}{separator}{from}_{to}", hash.finalize()))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "control-zmq")]
    module.add("NATIVE_NIXL_API_VERSION", 1)?;
    #[cfg(feature = "control-zmq")]
    module.add("NATIVE_NIXL_ORDERED_API_VERSION", 1)?;
    #[cfg(feature = "control-zmq")]
    {
        module.add("NATIVE_MOONCAKE_TRANSFER_API_VERSION", 1)?;
        module.add("NATIVE_DEVICE_READ_API_VERSION", 1)?;
        module.add("NATIVE_DEVICE_READ_ORDERED_API_VERSION", 1)?;
        #[cfg(target_os = "linux")]
        module.add("NATIVE_XGMI_ORDERED_API_VERSION", 1)?;
        module.add("NATIVE_MOONCAKE_ORDERED_API_VERSION", 1)?;
        module.add_class::<device::push::OwnedBuffer>()?;
    }
    module.add("NATIVE_ENDPOINT_API_VERSION", 1)?;
    module.add("RUNTIME_PROVIDER_API_VERSION", 1)?;
    module.add_class::<NativeEndpoint>()?;
    module.add_function(wrap_pyfunction!(spec::resolve_native_spec, module)?)?;
    module.add_function(wrap_pyfunction!(ordered::describe_runtime_links, module)?)?;
    module.add_function(wrap_pyfunction!(
        ordered::identity::validate_runtime_edge,
        module
    )?)?;
    Ok(())
}

fn permanent(py: Python<'_>, reason: impl std::fmt::Display) -> PyErr {
    let error = py
        .import("vllm_omni.distributed.omni_connectors.connectors.base")
        .and_then(|module| module.getattr("PermanentTransferError"))
        .and_then(|class| class.call1((reason.to_string(),)));
    match error {
        Ok(exc) => PyErr::from_value(exc),
        Err(e) => e,
    }
}

enum Provider {
    Shm(Box<ShmBackend>),
    Store(Arc<store::Store>),
    #[cfg(feature = "control-zmq")]
    Nixl(Arc<device::nixl::Nixl>),
    #[cfg(feature = "control-zmq")]
    Registered(Arc<dyn device::Registered>),
}

fn retire(py: Python<'_>, provider: Provider) -> PyResult<()> {
    match provider {
        #[cfg(feature = "control-zmq")]
        Provider::Nixl(endpoint) => endpoint.stop(),
        #[cfg(feature = "control-zmq")]
        Provider::Registered(endpoint) => endpoint.stop(),
        Provider::Shm(backend) => py.detach(|| drop(backend)),
        Provider::Store(store) => {
            if let Some(workers) = store.workers() {
                workers.defer_retirement(store);
                workers.start_retirement(py)?;
            }
        }
    }
    Ok(())
}

/// In the common case the endpoint still holds an owner reference. When
/// close races the last operation, retire filesystem resources off the GIL.
struct Lease<'endpoint, 'py> {
    endpoint: &'endpoint NativeEndpoint,
    py: Python<'py>,
    provider: Option<Arc<Provider>>,
}

impl std::ops::Deref for Lease<'_, '_> {
    type Target = Provider;

    fn deref(&self) -> &Self::Target {
        self.provider.as_deref().unwrap()
    }
}

impl Drop for Lease<'_, '_> {
    fn drop(&mut self) {
        if let Some(provider) = Arc::into_inner(self.provider.take().unwrap()) {
            // Drop cannot raise. A failed SDK thread start leaves the
            // client fenced for a caller's next explicit drain or close.
            let _ = retire(self.py, provider);
        } else if self.endpoint.cache_writer.load(Relaxed)
            && self.endpoint.owner.lock().unwrap().is_none()
        {
            // The 100 ms close budget may already have expired. Dropping
            // the last operation lease must make progress without a caller.
            let closing = &self.endpoint.closing;
            self.py.detach(|| closing.lock().unwrap().step(true));
        }
    }
}

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct NativeEndpoint {
    #[pyo3(get)]
    name: String,
    separator: &'static str,
    #[pyo3(get)]
    stage_id: i64,
    config: Py<PyDict>,
    owner: Mutex<Option<Arc<Provider>>>,
    closing: Mutex<shm::Closing>,
    cache_writer: AtomicBool,
    store_workers: Option<Arc<store::Workers>>,
    #[cfg(feature = "control-zmq")]
    nixl: Option<Arc<device::nixl::Nixl>>,
    #[cfg(feature = "control-zmq")]
    registered: Option<Arc<dyn device::Registered>>,
    puts: AtomicU64,
    gets: AtomicU64,
    sent: AtomicU64,
}

impl NativeEndpoint {
    pub(crate) fn open(py: Python<'_>, name: &str, extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        let spec = Spec::parse(name, extra)?;
        let separator = match &spec.kind {
            Kind::Store(store::Config::Yuanrong { .. }) => ":",
            _ => "@",
        };
        let config = extra.copy()?;
        config.set_item("implementation", "rust")?;
        let (provider, store_workers) = match spec.kind {
            #[cfg(feature = "control-zmq")]
            Kind::Nixl(options) => (Provider::Nixl(device::nixl::Nixl::open(py, options)?), None),
            #[cfg(feature = "control-zmq")]
            Kind::Read(options) => (
                Provider::Registered(device::read::ReadEndpoint::open(py, *options)?),
                None,
            ),
            #[cfg(feature = "control-zmq")]
            Kind::Push(options) => (
                Provider::Registered(device::push::Push::open(py, options)?),
                None,
            ),
            Kind::Shm => (
                Provider::Shm(Box::new(py.detach(|| {
                    ShmBackend::open(spec.scope.as_deref(), spec.stage, spec.atomic, spec.wakeups)
                })?)),
                None,
            ),
            Kind::Store(config) => {
                let cache = StoreLimits::parse(extra, &config)?;
                let workers = store::Workers::new(py)?;
                let store = store::Store::open(py, config, &workers, cache)?;
                (Provider::Store(store), Some(workers))
            }
        };
        Ok(Self {
            name: name.to_owned(),
            separator,
            stage_id: spec.stage.map_or(-1, i64::from),
            config: config.unbind(),
            store_workers,
            #[cfg(feature = "control-zmq")]
            nixl: match &provider {
                Provider::Nixl(endpoint) => Some(endpoint.clone()),
                _ => None,
            },
            #[cfg(feature = "control-zmq")]
            registered: match &provider {
                Provider::Registered(endpoint) => Some(endpoint.clone()),
                _ => None,
            },
            owner: Mutex::new(Some(Arc::new(provider))),
            closing: Mutex::default(),
            cache_writer: AtomicBool::new(false),
            puts: AtomicU64::default(),
            gets: AtomicU64::default(),
            sent: AtomicU64::default(),
        })
    }

    fn try_lease<'py>(&self, py: Python<'py>) -> Option<Lease<'_, 'py>> {
        let provider = self.owner.lock().unwrap().clone()?;
        Some(Lease {
            endpoint: self,
            py,
            provider: Some(provider),
        })
    }

    fn lease<'py>(&self, py: Python<'py>) -> PyResult<Lease<'_, 'py>> {
        self.try_lease(py)
            .ok_or_else(|| PyRuntimeError::new_err("native connector is closed"))
    }

    /// The provider owns a separate source buffer through the terminal
    /// acknowledgement. A successful raw KV read transfers an independent
    /// tensor to the caller. Borrowed pool views must not opt in.
    pub(crate) fn owns_kv_tensors(&self) -> bool {
        #[cfg(feature = "control-zmq")]
        {
            self.nixl.is_some() || self.registered.is_some()
        }
        #[cfg(not(feature = "control-zmq"))]
        {
            false
        }
    }

    pub(crate) fn provider_name(&self) -> &str {
        &self.name
    }

    #[cfg(feature = "control-zmq")]
    pub(crate) fn cache_pair(&self) -> Option<&device::push::cache::Pair> {
        self.registered
            .as_ref()?
            .pusher()?
            .config()
            .cache
            .as_deref()
    }

    #[cfg(feature = "control-zmq")]
    pub(crate) fn projected_cache_pair(
        extra: &Bound<'_, PyDict>,
        stage: u32,
        rank: u32,
    ) -> PyResult<(String, String, u16)> {
        // Use the same resolver and typed config as endpoint startup.
        // This never opens a listener or loads a vendor SDK.
        let projected = resolve_native_spec(
            "MooncakeTransferEngineConnector",
            extra,
            Some(stage),
            None,
            Some(0),
            Some(1),
            Some("kv_transfer"),
            rank,
            0,
            true,
        )?;
        let cfg = device::push::Config::parse(&projected)?;
        let pair = cfg
            .cache
            .ok_or_else(|| PyValueError::new_err("missing paired KV layout"))?;
        Ok((pair.identity, cfg.bind.host, cfg.bind.port))
    }

    #[cfg(feature = "control-zmq")]
    pub(crate) fn authorize_cache(
        &self,
        py: Python<'_>,
        host: &str,
        port: u16,
        epoch: &str,
    ) -> PyResult<()> {
        let _lease = self.lease(py)?;
        self.registered
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("missing paired cache endpoint"))?
            .authorize_cache(py, host, port, epoch)
    }

    pub(crate) fn validate_pair(&self, extra: &Bound<'_, PyDict>) -> PyResult<()> {
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            let spec = Spec::parse(&self.name, extra)?;
            let matches = match &spec.kind {
                Kind::Push(config) => Some(config) == endpoint.pusher().map(|push| push.config()),
                Kind::Read(config) => Some(config.as_ref()) == endpoint.read_config(),
                _ => false,
            };
            if matches && spec.stage.map_or(-1, i64::from) == self.stage_id {
                return Ok(());
            }
        }
        let _ = extra;
        Err(PyValueError::new_err(
            "paired transfer endpoint and stage route disagree",
        ))
    }

    pub(crate) fn paired_sender(&self) -> Option<(String, u16)> {
        #[cfg(feature = "control-zmq")]
        {
            self.registered.as_ref().and_then(|paired| paired.sender())
        }
        #[cfg(not(feature = "control-zmq"))]
        {
            None
        }
    }

    pub(crate) fn put_object(
        &self,
        py: Python<'_>,
        from: &str,
        to: &str,
        key: &str,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<Put> {
        self.publish_object(py, from, to, key, obj, false)
    }

    /// A caller that may retry or choose inline output needs a definite
    /// negative receipt. The SDK may raise even after accepting the data.
    pub(crate) fn put_strict(
        &self,
        py: Python<'_>,
        from: &str,
        to: &str,
        key: &str,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<Put> {
        self.publish_object(py, from, to, key, obj, true)
    }

    fn publish_object(
        &self,
        py: Python<'_>,
        from: &str,
        to: &str,
        key: &str,
        obj: &Bound<'_, PyAny>,
        strict: bool,
    ) -> PyResult<Put> {
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            let _lease = self.lease(py)?;
            return Ok(self.count_put(endpoint.put(py, key, obj)?));
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            let _lease = self.lease(py)?;
            return Ok(self.count_put(endpoint.put(
                py,
                &Self::_make_key(key, from, to, self.separator),
                obj,
            )?));
        }
        let bytes = codec::encode(py, obj)?;
        let result = match &*self.lease(py)? {
            #[cfg(feature = "control-zmq")]
            Provider::Nixl(_) | Provider::Registered(_) => {
                unreachable!("raw publication is handled before encoding")
            }
            Provider::Shm(backend) => shm::publish(py, backend, to, key, &bytes)?,
            Provider::Store(store) if store.cache.is_some() => {
                return Err(PyValueError::new_err(
                    "Store cache requires a native request admission",
                ));
            }
            Provider::Store(store) => store.put(
                py,
                &Self::_make_key(key, from, to, self.separator),
                &bytes,
                strict,
            )?,
        };
        Ok(self.count_put(result))
    }

    pub(crate) fn publish_store_frame(
        &self,
        py: Python<'_>,
        key: &str,
        frame: Py<PyBytes>,
        lease: &Arc<ReadLease>,
        end: Duration,
    ) -> PyResult<()> {
        let endpoint = self.lease(py)?;
        let Provider::Store(store) = &*endpoint else {
            return Err(PyValueError::new_err("expected a Store cache endpoint"));
        };
        if store
            .cache
            .is_none_or(|limits| frame.bind(py).as_bytes().len() as u64 > limits.max_bytes)
        {
            return Err(PyValueError::new_err(
                "unconfigured or oversize Store cache frame",
            ));
        }
        let physical = Self::_make_key(key, "0", "1", self.separator);
        let put = self.count_put(store.put_cache(py, physical, frame, lease, end)?);
        if !put.0 {
            return Err(PyRuntimeError::new_err("Store cache publication rejected"));
        }
        Ok(())
    }

    pub(crate) fn publish_cache(
        &self,
        py: Python<'_>,
        from: &str,
        to: &str,
        key: &str,
        parent: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Option<CachePublication>> {
        if self.name == "SharedMemoryConnector" {
            let bytes = codec::encode(py, data)?;
            self.cache_writer.store(true, Relaxed);
            let lease = self.lease(py)?;
            let Provider::Shm(backend) = &*lease else {
                unreachable!()
            };
            let receipt = shm::publish_cache(py, backend, to, key, &bytes, parent)?;
            if receipt.is_some() {
                self.record_put(bytes.len());
            }
            return Ok(receipt.map(CachePublication::Shm));
        }
        #[cfg(feature = "control-zmq")]
        if let Some(push) = self
            .registered
            .as_ref()
            .and_then(|endpoint| endpoint.pusher())
        {
            let _lease = self.lease(py)?;
            let wire = Self::_make_key(key, from, to, self.separator);
            let offer = push.publish(py, &wire, data)?;
            if let Some(offer) = &offer {
                self.record_put(offer.size);
            }
            return Ok(offer.map(CachePublication::Offer));
        }
        Ok(self
            .put_strict(py, from, to, key, data)?
            .0
            .then(|| CachePublication::Key(key.to_owned())))
    }

    pub(crate) fn retire_cache(
        &self,
        py: Python<'_>,
        publications: &[&CachePublication],
        parents: Option<&[String]>,
    ) -> PyResult<usize> {
        if self.name == "SharedMemoryConnector" {
            // After owner.take(), closing keeps every pending KV packet
            // until the last publisher settles. No lease can be resurrected.
            let Some(lease) = self.try_lease(py) else {
                return Ok(0);
            };
            let Provider::Shm(backend) = &*lease else {
                unreachable!()
            };
            let tickets = publications
                .iter()
                .map(|p| {
                    let CachePublication::Shm(ticket) = p else {
                        unreachable!()
                    };
                    ticket
                })
                .collect::<Vec<_>>();
            return Ok(py.detach(|| backend.retire_cache(&tickets, parents))?);
        }
        let mut count = 0;
        let mut error = None;
        for publication in publications {
            match self.retire_one(py, publication) {
                Ok(done) => count += usize::from(done),
                Err(e) => error = Some(e),
            }
        }
        error.map_or(Ok(count), Err)
    }

    fn retire_one(&self, py: Python<'_>, publication: &CachePublication) -> PyResult<bool> {
        match publication {
            CachePublication::Shm(_) => unreachable!(),
            CachePublication::Key(key) => self.cleanup(py, key),
            CachePublication::Retained => Ok(false),
            #[cfg(feature = "control-zmq")]
            CachePublication::Offer(offer) => {
                let Some(_lease) = self.try_lease(py) else {
                    return Ok(false);
                };
                Ok(self
                    .registered
                    .as_ref()
                    .and_then(|endpoint| endpoint.pusher())
                    .is_some_and(|push| push.withdraw(offer)))
            }
        }
    }

    pub(crate) fn cleanup(&self, py: Python<'_>, request_id: &str) -> PyResult<bool> {
        // A logical key alone cannot prove ownership of a registered
        // generation. Push cache transfers retain an exact offer instead.
        #[cfg(feature = "control-zmq")]
        if self.registered.is_some() {
            return Ok(false);
        }
        self.cleanup_wire(py, request_id)
    }

    fn cleanup_wire(&self, py: Python<'_>, request_id: &str) -> PyResult<bool> {
        let Some(provider) = self.try_lease(py) else {
            return Ok(false);
        };
        match &*provider {
            Provider::Shm(backend) => Ok(py.detach(|| backend.cleanup(request_id))?),
            #[cfg(feature = "control-zmq")]
            Provider::Nixl(endpoint) => Ok(endpoint.cleanup(request_id, false)? != 0),
            #[cfg(feature = "control-zmq")]
            Provider::Registered(endpoint) => Ok(endpoint.cleanup(request_id, false)? != 0),
            Provider::Store(_) => Ok(false),
        }
    }

    fn count_put(&self, result: Put) -> Put {
        if result.0 {
            self.record_put(result.1);
        }
        result
    }

    fn record_put(&self, size: usize) {
        self.puts.fetch_add(1, Relaxed);
        self.sent.fetch_add(size as u64, Relaxed);
    }

    pub(crate) fn get_object(
        &self,
        py: Python<'_>,
        from: &str,
        to: &str,
        key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Option<f64>,
    ) -> PyResult<Get> {
        self.read_object(py, key, Some((from, to)), metadata, deadline, None)
    }

    /// Ordered producers include the complete edge namespace in the key.
    /// Keep that exact key for both the read and any later abandon.
    pub(crate) fn get_ordered_frame(
        &self,
        py: Python<'_>,
        key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Option<f64>,
    ) -> PyResult<Get> {
        self.read_object(py, key, None, metadata, deadline, None)
    }

    /// NIXL may retain an unanswered GET between polling attempts. Other
    /// providers retire their own per-call handles on return or expiry.
    pub(crate) fn abandon_kv(&self, key: &str, lease: &Arc<ReadLease>) {
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            endpoint.abandon(key, Some(lease));
        }
        #[cfg(not(feature = "control-zmq"))]
        let _ = (key, lease);
    }

    pub(crate) fn read_object(
        &self,
        py: Python<'_>,
        key: &str,
        stages: Option<(&str, &str)>,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Option<f64>,
        lease: Option<&Arc<ReadLease>>,
    ) -> PyResult<Get> {
        let end = parse_deadline(deadline)?;
        if lease.is_some_and(|l| l.revoked()) {
            // Displacement can win after the background poll check but
            // before provider admission. No claim has occurred here.
            // The KV caller still checks its own foreground flight.
            return Ok(None);
        }
        let result = match &*self.lease(py)? {
            #[cfg(feature = "control-zmq")]
            Provider::Nixl(endpoint) => endpoint.get(py, key, metadata, end, lease)?,
            #[cfg(feature = "control-zmq")]
            Provider::Registered(endpoint) => {
                let physical =
                    stages.map(|(from, to)| Self::_make_key(key, from, to, self.separator));
                endpoint.get(
                    py,
                    key,
                    physical.as_deref().unwrap_or(key),
                    metadata,
                    device::ReadOptions {
                        deadline: end,
                        managed: false,
                        lease,
                    },
                )?
            }
            Provider::Shm(backend) => shm::claim(py, backend, key, metadata, end, lease)?,
            Provider::Store(store) => {
                let physical =
                    stages.map(|(from, to)| Self::_make_key(key, from, to, self.separator));
                store.get(py, key, physical.as_deref().unwrap_or(key), end, lease)?
            }
        };
        if result.is_some() {
            self.gets.fetch_add(1, Relaxed);
        }
        Ok(result)
    }
}

#[pymethods]
impl NativeEndpoint {
    #[new]
    fn new(py: Python<'_>, name: &str, extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        Self::open(py, name, extra)
    }

    #[getter]
    fn backend(&self) -> &'static str {
        "rust"
    }

    #[getter]
    pub(crate) fn supports_raw_data(&self) -> bool {
        #[cfg(feature = "control-zmq")]
        {
            self.nixl.is_some() || self.registered.is_some()
        }
        #[cfg(not(feature = "control-zmq"))]
        {
            false
        }
    }

    #[cfg(feature = "control-zmq")]
    pub(crate) fn get_connection_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match &*self.lease(py)? {
            Provider::Nixl(endpoint) => endpoint.info(py),
            Provider::Registered(endpoint) => endpoint.info(py),
            _ => Ok(PyDict::new(py)),
        }
    }

    pub(crate) fn verify_ordered_source(
        &self,
        py: Python<'_>,
        receipt: &Bound<'_, PyDict>,
        identity: &str,
    ) -> PyResult<()> {
        #[cfg(feature = "control-zmq")]
        if let Provider::Nixl(endpoint) = &*self.lease(py)? {
            return endpoint.verify_source(py, receipt, identity);
        }
        let _ = (py, receipt, identity);
        Err(PyValueError::new_err(
            "ordered source verification requires a NIXL endpoint",
        ))
    }

    #[cfg(feature = "control-zmq")]
    fn update_sender_info(
        &self,
        py: Python<'_>,
        sender_host: &str,
        sender_zmq_port: u16,
    ) -> PyResult<()> {
        match &*self.lease(py)? {
            Provider::Nixl(endpoint) => endpoint.update(sender_host, sender_zmq_port),
            _ => Err(PyValueError::new_err(
                "endpoint does not use a sender address",
            )),
        }
    }

    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.config.bind(py).copy()
    }

    fn put(
        &self,
        py: Python<'_>,
        from_stage: &Bound<'_, PyAny>,
        to_stage: &Bound<'_, PyAny>,
        put_key: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Put> {
        self.put_object(
            py,
            from_stage.str()?.to_str()?,
            to_stage.str()?.to_str()?,
            put_key,
            data,
        )
    }

    #[pyo3(signature=(from_stage, to_stage, get_key, metadata=None, *, deadline=None))]
    fn get(
        &self,
        py: Python<'_>,
        from_stage: &Bound<'_, PyAny>,
        to_stage: &Bound<'_, PyAny>,
        get_key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Option<f64>,
    ) -> PyResult<Get> {
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            let _lease = self.lease(py)?;
            let wire = Self::_make_key(
                get_key,
                from_stage.str()?.to_str()?,
                to_stage.str()?.to_str()?,
                self.separator,
            );
            let result = endpoint.get(
                py,
                get_key,
                &wire,
                metadata,
                device::ReadOptions {
                    deadline: parse_deadline(deadline)?,
                    managed: true,
                    lease: None,
                },
            )?;
            if result.is_some() {
                self.gets.fetch_add(1, Relaxed);
            }
            return Ok(result);
        }
        self.get_object(
            py,
            from_stage.str()?.to_str()?,
            to_stage.str()?.to_str()?,
            get_key,
            metadata,
            deadline,
        )
    }

    #[pyo3(signature=(from_stage, to_stage, get_key, metadata=None, *, deadline))]
    fn get_with_deadline(
        &self,
        py: Python<'_>,
        from_stage: &Bound<'_, PyAny>,
        to_stage: &Bound<'_, PyAny>,
        get_key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: f64,
    ) -> PyResult<Get> {
        self.get(py, from_stage, to_stage, get_key, metadata, Some(deadline))
    }

    pub(crate) fn abandon_get(&self, py: Python<'_>, get_key: &str) {
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            endpoint.abandon(get_key);
            return;
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            endpoint.abandon(get_key, None);
            return;
        }
        if let Some(Provider::Store(store)) = self.try_lease(py).as_deref() {
            store.abandon(get_key);
        }
    }

    #[pyo3(name = "cleanup", signature = (request_id, from_stage=None, to_stage=None))]
    fn cleanup_key(
        &self,
        py: Python<'_>,
        request_id: &str,
        from_stage: Option<&Bound<'_, PyAny>>,
        to_stage: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        match (from_stage, to_stage) {
            (None, None) => self.cleanup_wire(py, request_id),
            #[cfg(feature = "control-zmq")]
            (Some(from), Some(to)) if self.registered.is_some() => self.cleanup_wire(
                py,
                &Self::_make_key(
                    request_id,
                    from.str()?.to_str()?,
                    to.str()?.to_str()?,
                    self.separator,
                ),
            ),
            _ => Err(PyValueError::new_err(
                "stage-qualified cleanup requires a paired transfer provider and both stages",
            )),
        }
    }

    fn cleanup_prefix(&self, py: Python<'_>, key_prefix: &str) -> PyResult<usize> {
        let Some(provider) = self.try_lease(py) else {
            return Ok(0);
        };
        match &*provider {
            Provider::Shm(backend) => {
                Ok(py.detach(|| backend.cleanup_available_prefix(key_prefix))?)
            }
            #[cfg(feature = "control-zmq")]
            Provider::Nixl(endpoint) => endpoint.cleanup(key_prefix, true),
            #[cfg(feature = "control-zmq")]
            Provider::Registered(endpoint) => endpoint.cleanup(key_prefix, true),
            Provider::Store(_) => Ok(0),
        }
    }

    #[pyo3(signature=(*, max_keys=64))]
    fn reap_consumed(&self, py: Python<'_>, max_keys: usize) -> PyResult<()> {
        let Some(provider) = self.try_lease(py) else {
            return Ok(());
        };
        match &*provider {
            Provider::Shm(backend) => {
                py.detach(|| backend.reap_consumed(max_keys));
            }
            #[cfg(feature = "control-zmq")]
            Provider::Nixl(endpoint) => endpoint.reap(),
            #[cfg(feature = "control-zmq")]
            Provider::Registered(endpoint) => endpoint.reap(),
            Provider::Store(_) => {}
        }
        Ok(())
    }

    fn get_wakeup_generation(&self, py: Python<'_>) -> Option<u64> {
        match &*self.try_lease(py)? {
            Provider::Shm(backend) => backend.get_wakeup_generation(),
            _ => None,
        }
    }

    #[pyo3(signature=(generation, *, timeout))]
    fn wait_for_change(&self, py: Python<'_>, generation: u64, timeout: f64) -> PyResult<bool> {
        let timeout = Duration::try_from_secs_f64(timeout)
            .map_err(|_| PyValueError::new_err("invalid wakeup timeout"))?;
        let Some(provider) = self.try_lease(py) else {
            return Ok(false);
        };
        match &*provider {
            Provider::Shm(backend) => {
                Ok(py.detach(|| backend.wait_for_change(generation, timeout)))
            }
            _ => Ok(false),
        }
    }

    fn health<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let provider = self.try_lease(py);
        let open = provider.is_some();
        let metrics = PyDict::new(py);
        metrics.set_item("status", if open { "healthy" } else { "closed" })?;
        metrics.set_item("puts", self.puts.load(Relaxed))?;
        metrics.set_item("gets", self.gets.load(Relaxed))?;
        metrics.set_item("bytes_transferred", self.sent.load(Relaxed))?;
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            endpoint.health(py, &metrics)?;
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            endpoint.health(py, &metrics)?;
        }
        if let Some(Provider::Store(store)) = provider.as_deref() {
            store.health(&metrics)?;
        } else if let Some(workers) = &self.store_workers {
            metrics.set_item("drained", workers.drain(py, Duration::ZERO)?)?;
        }
        if self.cache_writer.load(Relaxed) {
            self.cache_metrics(py, &metrics)?;
        }
        Ok(metrics)
    }

    pub(crate) fn close(&self, py: Python<'_>) -> PyResult<()> {
        let start = Instant::now();
        let provider = py.detach(|| {
            // Concurrent closers must all observe the publication fence.
            let mut closing = self.closing.lock().unwrap();
            let provider = self.owner.lock().unwrap().take();
            if self.cache_writer.load(Relaxed) {
                if let Some(Provider::Shm(backend)) = provider.as_deref() {
                    backend.fence_cache();
                    closing.retiring = provider;
                }
                return None;
            }
            if let Some(provider) = &provider {
                match &**provider {
                    Provider::Shm(backend) => {
                        backend.interrupt_wait();
                        backend.stop_publications();
                    }
                    Provider::Store(store) => store.stop(),
                    #[cfg(feature = "control-zmq")]
                    Provider::Nixl(endpoint) => endpoint.stop(),
                    #[cfg(feature = "control-zmq")]
                    Provider::Registered(endpoint) => endpoint.stop(),
                }
            }
            provider
        });
        if let Some(provider) = provider.and_then(Arc::into_inner) {
            retire(py, provider)?;
        }
        if self.cache_writer.load(Relaxed) {
            self.drain_cache(
                py,
                Duration::from_millis(100).saturating_sub(start.elapsed()),
            );
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            endpoint.drain(
                py,
                Duration::from_millis(100).saturating_sub(start.elapsed()),
            )?;
        }
        if let Some(workers) = &self.store_workers {
            workers.start_retirement(py)?;
            workers.drain(
                py,
                Duration::from_millis(100).saturating_sub(start.elapsed()),
            )?;
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            endpoint.drain(
                py,
                Duration::from_millis(100).saturating_sub(start.elapsed()),
            )?;
        }
        Ok(())
    }

    /// Wait for SDK retirement and all interpreter joins after close.
    #[pyo3(signature=(*, timeout=0.0))]
    fn drain(&self, py: Python<'_>, timeout: f64) -> PyResult<bool> {
        let start = Instant::now();
        let limit = Duration::try_from_secs_f64(timeout)
            .map_err(|_| PyValueError::new_err("invalid drain timeout"))?;
        if self.owner.lock().unwrap().is_some() {
            return Ok(false);
        }
        if self.cache_writer.load(Relaxed) {
            return Ok(self.drain_cache(py, limit.saturating_sub(start.elapsed())));
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.nixl {
            return endpoint.drain(py, limit.saturating_sub(start.elapsed()));
        }
        #[cfg(feature = "control-zmq")]
        if let Some(endpoint) = &self.registered {
            return endpoint.drain(py, limit.saturating_sub(start.elapsed()));
        }
        match &self.store_workers {
            Some(workers) => {
                workers.start_retirement(py)?;
                workers.drain(py, limit.saturating_sub(start.elapsed()))
            }
            None => Ok(true),
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.lease(slf.py())?;
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }

    #[staticmethod]
    fn serialize_obj<'py>(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        codec::encode_payload(py, obj)
    }

    #[staticmethod]
    fn deserialize_obj(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        codec::decode_payload(py, data)
    }

    #[staticmethod]
    #[pyo3(signature=(key,from_stage,to_stage,separator="@"))]
    fn _make_key(key: &str, from_stage: &str, to_stage: &str, separator: &str) -> String {
        format!("{key}{separator}{from_stage}_{to_stage}")
    }
}
