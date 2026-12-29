// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A request owns its receive through the last collective, including
//! follower-only work. Cancel invalidates a generation, but cannot let a
//! successor reuse the key while the old reader is still inside the SDK.
use super::*;

pub(super) struct Flight<'a> {
    session: &'a Session,
    pub request: &'a str,
    generation: u64,
    settled: bool,
}

impl Session {
    pub(super) fn begin<'a>(&'a self, request: &'a str) -> PyResult<Flight<'a>> {
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return Err(failed("native KV session is closed"));
        }
        if s.foreground.contains_key(request) {
            return Err(failed("concurrent foreground KV receive"));
        }
        s.generation = s
            .generation
            .checked_add(1)
            .ok_or_else(|| failed("KV generation overflow"))?;
        let generation = s.generation;
        s.foreground.insert(request.to_owned(), generation);
        Ok(Flight {
            session: self,
            request,
            generation,
            settled: false,
        })
    }

    pub(super) fn abort(&self, ids: &HashSet<String>) {
        let stale = {
            let mut s = self.state.lock().unwrap();
            s.stage.abort(ids);
            s.failed_sends
                .retain(|_, local| local.as_ref().is_none_or(|id| !ids.contains(id)));
            for id in ids {
                s.poisoned.remove(id);
                if let Some(generation) = s.foreground.get_mut(id) {
                    *generation = 0;
                }
            }
            let remove = if let Some(p) = s
                .prefetch
                .as_mut()
                .filter(|p| ids.contains(p.request.as_ref()))
            {
                p.retired = true;
                p.aborted = true;
                !p.running()
            } else {
                false
            };
            self.changed.notify_all();
            if remove {
                s.prefetch.take()
            } else {
                None
            }
        };
        drop(stale);
    }
}

impl Flight<'_> {
    pub fn check(&self) -> PyResult<()> {
        let s = self.session.state.lock().unwrap();
        if s.closed || s.foreground.get(self.request) != Some(&self.generation) {
            return Err(failed("native KV receive cancelled or session closed"));
        }
        if s.poisoned.contains(self.request) {
            return Err(failed("KV payload already claimed or terminally invalid"));
        }
        Ok(())
    }
    pub fn settle(&mut self) {
        self.settled = true;
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut s = self.session.state.lock().unwrap();
        if s.foreground.remove(self.request) == Some(self.generation) && !self.settled && !s.closed
        {
            s.poisoned.insert(self.request.to_owned());
        }
        self.session.changed.notify_all();
    }
}
