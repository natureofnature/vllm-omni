# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Order KV pack and unpack against unordered provider storage reuse."""

import struct

import pytest
import torch

from tests.helpers.device import DEVICE_MODULE, DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(
    DEVICE_TYPE != "cuda" or not torch.cuda.is_available(), reason="requires two independent CUDA streams"
)
@pytest.mark.parametrize("fail_second_copy", [False, True])
def test_native_kv_device_lease(monkeypatch, fail_second_copy):
    plan = pytest.importorskip("_omni_shm").KVPlan
    device = torch.device(DEVICE_TYPE, 0)
    key = torch.arange(72, dtype=torch.float32).reshape(4, 3, 6)
    value = torch.arange(72, dtype=torch.bfloat16).reshape(4, 3, 6)
    meta = {"seq_len": 4, "pad": ""}
    packet = KVCacheTransferData("lease", {"key_cache": [key.to(device)], "value_cache": [value]}, [2], meta)
    expected = packet.to_bytes()
    if struct.unpack(">I", expected[:4])[0] % 4 == 0:
        meta["pad"] = "x"
        expected = packet.to_bytes()
    assert struct.unpack(">I", expected[:4])[0] % 4 != 0
    raw = plan.encode_tensor(packet)
    assert raw.device == device and raw.cpu().numpy().tobytes() == expected

    reader, writer = DEVICE_MODULE.Stream(), DEVICE_MODULE.Stream()
    original = torch.Tensor.clone
    clones = 0

    def slow_clone(tensor, *args, **kwargs):
        nonlocal clones
        if tensor.device == device and tensor.dtype == torch.uint8:
            clones += 1
            if clones == 1:
                # Hold the copy behind work queued *after* any synchronizing
                # header D2H. An independent writer need not wait for this.
                DEVICE_MODULE._sleep(500_000_000)
            if clones == 2 and fail_second_copy:
                raise RuntimeError("injected clone failure")
        return original(tensor, *args, **kwargs)

    with monkeypatch.context() as m, DEVICE_MODULE.stream(reader):
        m.setattr(torch.Tensor, "clone", slow_clone)
        if fail_second_copy:
            with pytest.raises(RuntimeError, match="injected clone"):
                plan.decode(raw)
        else:
            output = plan.decode(raw)
        finished = reader.query()
    with DEVICE_MODULE.stream(writer):
        raw.zero_()
    writer.synchronize()
    reader.synchronize()
    assert clones == 2 and finished
    if not fail_second_copy:
        caches = output["layer_blocks"]
        assert caches["key_cache"][0].device == caches["value_cache"][0].device == device
        assert torch.equal(caches["key_cache"][0].cpu(), key)
        assert torch.equal(caches["value_cache"][0].cpu(), value)
        assert output["metadata"] == meta
