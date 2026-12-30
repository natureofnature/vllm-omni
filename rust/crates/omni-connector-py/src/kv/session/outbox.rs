// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A release may race an SDK put. Until this generation accepts the
//! published keys the sender owns rollback, even for a late success.
use super::*;

pub(super) struct Lease {
    owner: String,
    sending: bool,
    publications: Vec<CachePublication>,
    generation: Arc<()>,
}

pub(super) struct Token {
    stream: String,
    generation: Arc<()>,
}

impl Session {
    pub(super) fn register(&self, owner: &str, stream: &str) -> PyResult<()> {
        let binding = self
            .binding
            .as_ref()
            .filter(|_| self.cfg.send)
            .ok_or_else(|| invalid("not a bound KV source"))?;
        binding.check_stream(owner, stream)?;
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return Err(failed("native KV session is closed"));
        }
        let slot = s.outbox.entry(stream.to_string()).or_insert_with(|| Lease {
            owner: owner.to_owned(),
            sending: false,
            publications: Vec::new(),
            generation: Arc::new(()),
        });
        if slot.owner != owner {
            return Err(invalid("KV registration changed worker ID"));
        }
        Ok(())
    }

    pub(super) fn start_send(&self, owner: &str, stream: String) -> PyResult<Token> {
        let mut s = self.state.lock().unwrap();
        let row = s
            .outbox
            .get_mut(&stream)
            .ok_or_else(|| invalid("unregistered KV admission"))?;
        if row.owner != owner || row.sending {
            return Err(invalid("KV admission cannot be reused"));
        }
        row.sending = true;
        Ok(Token {
            stream,
            generation: row.generation.clone(),
        })
    }

    pub(super) fn send_live(
        &self,
        token: &Token,
        publications: Option<&[CachePublication]>,
    ) -> bool {
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return false;
        }
        let Some(row) = s
            .outbox
            .get_mut(&token.stream)
            .filter(|r| Arc::ptr_eq(&token.generation, &r.generation))
        else {
            return false;
        };
        if let Some(publications) = publications {
            row.publications = publications.to_vec();
        }
        true
    }

    pub(super) fn release(&self, py: Python<'_>, ids: Vec<String>) -> PyResult<usize> {
        let Some(binding) = self.binding.as_ref().filter(|_| self.cfg.send) else {
            return Ok(0);
        };
        let mut retired = Vec::new();
        {
            let mut s = self.state.lock().unwrap();
            for id in ids {
                // CFG branches retire from the scheduler before the parent
                // consumes them. Only the parent closes the entire group.
                if id.len() != 32 {
                    continue;
                }
                for suffix in ["", "__cfg_text", "__cfg_img"] {
                    if !binding.collector && !suffix.is_empty() {
                        break;
                    }
                    if let Some(token) = s.outbox.remove(&format!("{id}{suffix}")) {
                        retired.extend(token.publications);
                    }
                }
            }
        }
        let endpoint = self.endpoint()?;
        let mut count = 0;
        let mut error = None;
        for publication in retired {
            match endpoint.retire_cache(py, &publication) {
                Ok(done) => count += usize::from(done),
                Err(e) => error = Some(e),
            }
        }
        error.map_or(Ok(count), Err)
    }
}
