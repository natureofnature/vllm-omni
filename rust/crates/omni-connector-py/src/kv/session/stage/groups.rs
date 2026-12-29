// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The diffusion world can represent a single TP x SP or FS x replicate
//! grid. A rank-local leader is unsafe if the topology leaves any more
//! replicas. All decisions and tensor broadcasts use that same full grid.
use super::*;

fn degree(config: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    attr(config, name)?
        .map(|v| v.extract::<usize>())
        .transpose()
        .map(|n| n.unwrap_or(1))
}

fn ranks(group: &Group, py: Python<'_>) -> PyResult<Vec<usize>> {
    let raw = group.handle(py)?;
    let members = raw.getattr("ranks")?.extract::<Vec<usize>>()?;
    if members.len() != group.size
        || members.iter().collect::<HashSet<_>>().len() != group.size
        || raw.getattr("rank")?.extract::<usize>()? != members[group.rank]
    {
        return Err(invalid("invalid diffusion group rank membership"));
    }
    Ok(members)
}

pub(super) fn layout(
    owner: &Session,
    config: &Bound<'_, PyAny>,
    raw: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let world = &owner.groups.world;
    let tp = &owner.groups.tp;
    let sp = &owner.groups.sp;
    let fs = Group::read(raw, "fs")?;
    let replicate = Group::read(raw, "replicate")?;
    if owner.groups.cfg.size != 1
        || Group::read(raw, "pp")?.size != 1
        || Group::read(raw, "dp")?.size != 1
    {
        return Err(invalid(
            "diffusion stage payload requires one CFG, pipeline and data replica",
        ));
    }
    let mut hsdp = fs.size > 1 || replicate.size > 1;
    if let Some(parallel) = attr(config, "parallel_config")? {
        for name in [
            "pipeline_parallel_size",
            "cfg_parallel_size",
            "data_parallel_size",
        ] {
            if degree(&parallel, name)? != 1 {
                return Err(invalid(format!(
                    "unsupported diffusion stage payload topology: {name}"
                )));
            }
        }
        let configured = attr(&parallel, "use_hsdp")?
            .map(|v| v.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        if hsdp && !configured {
            return Err(invalid("unexpected HSDP groups for diffusion stage"));
        }
        hsdp = configured;
        if hsdp
            && (degree(&parallel, "hsdp_shard_size")? != fs.size
                || degree(&parallel, "hsdp_replicate_size")? != replicate.size)
        {
            return Err(invalid(
                "diffusion HSDP group size disagrees with configuration",
            ));
        }
        if degree(&parallel, "tensor_parallel_size")? != tp.size
            || degree(&parallel, "sequence_parallel_size")? != sp.size
        {
            return Err(invalid(
                "diffusion TP or SP group size disagrees with configuration",
            ));
        }
    }
    if hsdp && tp.size > 1 {
        return Err(invalid("mixed HSDP and TP payload groups are unsupported"));
    }
    let (inner, outer) = if hsdp { (&fs, &replicate) } else { (tp, sp) };
    if inner.size.checked_mul(outer.size) != Some(world.size)
        || inner.rank + inner.size * outer.rank != world.rank
    {
        return Err(invalid(
            "diffusion payload groups must span exactly one ordered world",
        ));
    }
    if world.size > 1 {
        let py = config.py();
        let all = ranks(world, py)?;
        // HSDP may overlay an SP-only model. Its shard and replicate
        // dimensions replace SP for fanout and must span that same world.
        if hsdp && sp.size > 1 && (sp.rank != world.rank || ranks(sp, py)? != all) {
            return Err(invalid("HSDP overlay requires a full-world SP group"));
        }
        let start = outer.rank * inner.size;
        let column = all.iter().skip(inner.rank).step_by(inner.size).copied();
        if inner.size > 1 && ranks(inner, py)? != all[start..start + inner.size]
            || outer.size > 1 && !ranks(outer, py)?.into_iter().eq(column)
        {
            return Err(invalid(
                "diffusion group ranks do not cover the world in mesh order",
            ));
        }
    }
    Ok(())
}

impl StageTransfer {
    pub(super) fn vote<T>(
        &self,
        py: Python<'_>,
        label: &str,
        result: PyResult<T>,
        signature: impl FnOnce(&T) -> Vec<String>,
    ) -> PyResult<T> {
        let vote = match &result {
            Ok(value) => (label.to_owned(), 1, signature(value)),
            Err(_) => (label.to_owned(), -1, vec![]),
        };
        let good = self.owner.groups.world.agree(py, &vote)?;
        let value = result?;
        if !good {
            return Err(failed(format!("peer rejected diffusion {label}")));
        }
        Ok(value)
    }
}
