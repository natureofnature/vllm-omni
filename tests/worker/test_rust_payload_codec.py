# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native connector codec interoperability, lifetime and malformed-frame checks."""

import dataclasses
import enum
import gc

import msgspec
import numpy as np
import pytest
import torch
from PIL import Image
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("_omni_shm")


def _cross(native, obj):
    python = OmniSerde()
    wire = native.encode_payload(obj)
    reference = python.serialize(obj)
    assert isinstance(wire, bytes)
    assert wire == reference
    return native.decode_payload(reference), python.deserialize(wire)


def test_scalar_boundaries_and_nested_records(native):
    @dataclasses.dataclass
    class Record:
        layers: dict[int, list[int]]
        flags: tuple[bool, None]
        window: slice

    payload = {
        "layers": Record(
            {-1: [-(2**63), -32769, -129, -33, -32, 0], 24: [127, 128, 255, 256, 2**32, 2**64 - 1]},
            (False, None),
            slice(1, None, 3),
        ),
        "strings": ["语音", *("x" * n for n in (0, 31, 32, 255, 256, 65536))],
        "blobs": [b"", bytearray(b"\x00"), memoryview(b"audio"), b"x" * 65536],
        "floats": [1.25, -0.0, float("inf")],
        "counts": list(range(17)),
        "metadata": {idx: {"ok": True} for idx in range(16)},
    }
    actual, expected = _cross(native, payload)
    assert actual == expected
    assert native.decode_payload(b"\xca?\x80\x00\x00") == 1.0


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor(True),
        torch.tensor(-3, dtype=torch.int64),
        torch.tensor(2.0, requires_grad=True),
        torch.arange(16, dtype=torch.bfloat16).reshape(4, 4).T,
        torch.arange(6, dtype=torch.float16).as_strided((5, 1), (1, 3)),
        torch.empty((2, 0, 5), dtype=torch.bfloat16),
        torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex128),
        torch.empty((0,), dtype=torch.uint8),
    ],
)
def test_torch_wire_and_ownership(native, value):
    actual, expected = _cross(native, value)
    torch.testing.assert_close(actual, value, rtol=0, atol=0)
    torch.testing.assert_close(expected, value, rtol=0, atol=0)
    assert actual.device.type == "cpu" and actual.is_contiguous()
    assert not actual.requires_grad
    if value.numel():
        assert actual.data_ptr() % actual.element_size() == 0
        actual.zero_()
        torch.testing.assert_close(expected, value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "value",
    [
        torch.arange(4)[::2][:1],
        torch.arange(4)[::2][:0],
        torch.tensor([5]).as_strided((1,), (0,)),
        torch.tensor([1 + 2j]).conj(),
        torch._neg_view(torch.arange(4)),
    ],
)
def test_tensor_logical_view_values(native, value):
    resolved = value.resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
    wire = native.encode_payload(value)
    assert wire == OmniSerde().serialize(resolved)
    torch.testing.assert_close(native.decode_payload(wire), resolved, rtol=0, atol=0)
    torch.testing.assert_close(OmniSerde().deserialize(wire), resolved, rtol=0, atol=0)


def test_mutable_wire_input_and_repeated_tensor_are_independent(native):
    source = torch.arange(10, dtype=torch.bfloat16)
    frame = bytearray(native.encode_payload([source, source]))
    source.zero_()
    first, second = native.decode_payload(memoryview(frame))
    frame[:] = bytes(len(frame))
    del frame
    gc.collect()
    first.fill_(4)
    torch.testing.assert_close(second, torch.arange(10, dtype=torch.bfloat16), rtol=0, atol=0)


@pytest.mark.parametrize(
    "array",
    [
        np.array(7),
        np.zeros((0, 2), dtype=np.int16),
        np.arange(16, dtype=">i4").reshape(4, 4).T,
        np.array(["猫", "犬"]),
        np.array(["2025-01-01"], dtype="datetime64[D]"),
    ],
)
def test_numpy_wire(native, array):
    actual, expected = _cross(native, array)
    assert actual.dtype == expected.dtype == array.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "mode", ["L", "P", "LA", "La", "PA", "RGB", "HSV", "LAB", "YCbCr", "RGBA", "RGBa", "RGBX", "CMYK"]
)
def test_pil_wire(native, mode):
    size = (4, 3)
    raw = bytes((17 * i + 5) % 256 for i in range(len(Image.new(mode, size).tobytes())))
    image = Image.frombytes(mode, size, raw)
    actual, expected = _cross(native, image)
    assert actual.mode == expected.mode == mode
    assert actual.size == expected.size == image.size
    assert actual.tobytes() == expected.tobytes() == image.tobytes()


def test_reject_bit_packed_image_before_publication(native):
    image = Image.new("1", (4, 3), 1)
    with pytest.raises(ValueError, match="image mode"):
        native.encode_payload(image)
    with pytest.raises(ValueError, match="image mode"):
        native.decode_payload(OmniSerde().serialize(image))


def test_array_keys_restore_as_tuples_only_in_key_position(native):
    payload = {(0, 1): 3, ((2, 3), (), 1.0): 5, (): True, (None, b"abcd"): [1, [2]]}
    actual, expected = _cross(native, payload)
    assert actual == expected == payload


def test_reject_non_roundtrippable_keys_before_publication(native):
    for key in (torch.tensor(1), (torch.tensor(2),), frozenset({1}), (frozenset({3, 4}),)):
        with pytest.raises(TypeError, match="payload key"):
            native.encode_payload({key: 1})


def test_model_struct_omits_only_defaults(native):
    payload = OmniPayloadStruct(
        meta=MetaStruct(finished=torch.tensor(False), skip_generation=False, chunk_seq=0),
        codes=CodesStruct(audio=torch.arange(8).reshape(2, 4)),
    )
    actual, expected = _cross(native, payload)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert set(actual["meta"]) == {"finished", "skip_generation", "chunk_seq"}


def test_struct_factories_and_unset_presence(native):
    class Sparse(msgspec.Struct, omit_defaults=True):
        samples: list[int] = msgspec.field(default_factory=list)
        labels: dict[str, int] = msgspec.field(default_factory=dict)
        flags: set[int] = msgspec.field(default_factory=set)
        custom: list[int] = msgspec.field(default_factory=lambda: [])
        present: object = msgspec.UNSET

    class Required(msgspec.Struct):
        marker: object = msgspec.UNSET

    for item in (Sparse(), Sparse([1], {"x": 2}, {3}, [], None), Required(), Required(None)):
        actual, expected = _cross(native, item)
        assert actual == expected
    assert native.decode_payload(native.encode_payload(Sparse())) == {"custom": []}
    assert native.decode_payload(native.encode_payload(Required(None))) == {"marker": None}


def test_plain_enum_values_keys_and_real_sampling_params(native):
    class Action(enum.Enum):
        CHUNK = 3
        STEP = "step"
        PAIR = (1, 2)

    for request in (
        {Action.CHUNK: Action.STEP, Action.PAIR: [Action.CHUNK]},
        SamplingParams(output_kind=RequestOutputKind.DELTA),
        SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY, stop=["stop"], max_tokens=7),
    ):
        actual, expected = _cross(native, request)
        assert actual == expected


def test_enum_key_collisions_fail_before_publication(native):
    class Action(enum.Enum):
        CHUNK = 3
        START = 1
        PAIR = (3, 4)

    class Other(enum.Enum):
        CHUNK = 3

    for left, right in (
        (Action.CHUNK, 3),
        (Action.CHUNK, 3.0),
        (Action.START, True),
        (Action.CHUNK, Other.CHUNK),
        (Action.PAIR, (3, 4)),
        (("L", Action.CHUNK), ("L", 3)),
        ((("L", Action.START),), (("L", 1.0),)),
    ):
        for a, b in ((left, right), (right, left)):
            payload = {"header": 1, a: "a", "metadata": 2, b: "b"}
            with pytest.raises(ValueError, match="duplicate normalized"):
                native.encode_payload(payload)


def test_dataclass_unset_and_tagged_map_header(native):
    @dataclasses.dataclass
    class OptionalField:
        marker: object = msgspec.UNSET

    tagged = msgspec.defstruct("Tagged", [(f"a{i}", object, None) for i in range(15)], tag=True, omit_defaults=True)
    for obj in (OptionalField(), OptionalField(None), tagged()):
        actual, expected = _cross(native, obj)
        assert actual == expected
    for cls in (OptionalField, tagged):
        with pytest.raises(TypeError):
            native.encode_payload(cls)


def _request():
    completion = CompletionOutput(
        index=0,
        text="test",
        token_ids=[7],
        cumulative_logprob=-0.25,
        logprobs=[{7: Logprob(-0.25, rank=1, decoded_token="test")}],
    )
    completion.multimodal_output = MultimodalPayload.from_dict({"audio": torch.tensor([0.5]), "rate": 22050})
    request = RequestOutput(
        request_id="req",
        prompt="hello",
        prompt_token_ids=[11],
        prompt_logprobs=None,
        outputs=[completion],
        finished=True,
    )
    request.multimodal_output = {"hidden": torch.tensor(0.5)}
    return request


def test_request_output_and_dynamic_fields(native):
    request = _request()
    actual, expected = _cross(native, request)
    assert type(actual) is type(expected) is RequestOutput
    assert type(actual.outputs[0]) is CompletionOutput
    assert actual.outputs[0].logprobs == expected.outputs[0].logprobs == request.outputs[0].logprobs
    torch.testing.assert_close(actual.multimodal_output, expected.multimodal_output)
    torch.testing.assert_close(actual.outputs[0].multimodal_output, expected.outputs[0].multimodal_output)
    # A standalone CompletionOutput uses the dataclass's declared fields.
    actual, expected = _cross(native, request.outputs[0])
    assert actual.logprobs == expected.logprobs


@pytest.mark.parametrize("patch", [{"logprob": False}, {"logprob": "bad"}, {"rank": True}, {"decoded_token": 3}])
def test_invalid_logprob_metadata(native, patch):
    completion = _request().outputs[0]
    fields = msgspec.msgpack.decode(OmniSerde().serialize(completion))
    fields["logprobs"][0][7].update(patch)
    with pytest.raises(ValueError):
        native.decode_payload(msgspec.msgpack.encode(fields))


def test_omni_request_output_roundtrip_and_legacy_record(native):
    request = _request()
    request.prompt_token_id_logprobs = np.array([[-0.25]], dtype=np.float32)
    stage = OmniRequestOutput.from_stage_output(request, stage_id=1, final_output_type="text")
    legacy = {
        "request_id": "req",
        "finished": True,
        "stage_id": 1,
        "final_output_type": "text",
        "request_output": request,
    }
    for obj in (stage, legacy):
        actual, expected = _cross(native, obj)
        assert type(actual) is type(expected) is OmniRequestOutput
        assert actual.stage_id == expected.stage_id == 1
        assert actual.outputs[0].text == expected.outputs[0].text == "test"
        assert actual.prompt == expected.prompt == "hello"
        np.testing.assert_array_equal(actual.prompt_token_id_logprobs, expected.prompt_token_id_logprobs)
    diffusion = OmniRequestOutput.from_diffusion(
        request_id="img", images=[Image.new("RGB", (5, 2), "red")], prompt="red", metrics={"steps": 5}
    )
    actual, expected = _cross(native, diffusion)
    assert actual.images[0].tobytes() == expected.images[0].tobytes()
    assert actual.metrics == expected.metrics


def test_native_path_never_invokes_reference_codec(native, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("called Python serializer")

    monkeypatch.setattr(OmniSerde, "serialize", forbidden)
    monkeypatch.setattr(OmniSerde, "deserialize", forbidden)
    monkeypatch.setattr(msgspec.msgpack, "encode", forbidden)
    monkeypatch.setattr(msgspec.msgpack, "decode", forbidden)
    monkeypatch.setattr(msgspec, "convert", forbidden)
    data = _request()
    result = native.decode_payload(native.encode_payload(data))
    assert result.outputs[0].logprobs == data.outputs[0].logprobs


def test_every_truncation_and_trailing_bytes_fail(native):
    frame = native.encode_payload({"x": torch.arange(4, dtype=torch.bfloat16)})
    for n in range(len(frame)):
        with pytest.raises(ValueError):
            native.decode_payload(frame[:n])
    with pytest.raises(ValueError):
        native.decode_payload(frame + b"\xc0")


@pytest.mark.parametrize(
    "wire",
    [
        b"\xc1",
        b"\xd4\x00\x00",
        b"\xa1\xff",
        b"\x82\x01\xc0\x01\xc0",
        b"\x81\x80\x01",
        b"\x81\x91\x80\x01",
        b"\x82\x90\x01\x90\x02",
        b"\xc6\xff\xff\xff\xff",
        b"\xdd\xff\xff\xff\xff",
        b"\xdf\xff\xff\xff\xff",
        b"\x91" * 65 + b"\xc0",
    ],
)
def test_invalid_messagepack(native, wire):
    with pytest.raises(ValueError):
        native.decode_payload(wire)


@pytest.mark.parametrize("marker", [False, None, 0, 0.0, "", b"", [], {}])
def test_false_markers_are_plain_metadata(native, marker):
    value = {"__tensor__": marker, "__ndarray__": marker, "__pil_image__": marker, "data": [1, 2]}
    actual, expected = _cross(native, value)
    assert actual == expected == value


def test_typed_marker_priority_and_nested_validation(native):
    fields = {"__ndarray__": True, "__tensor__": 1, "dtype": "uint8", "shape": [1], "data": b"x"}
    actual, expected = _cross(native, fields)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    array = fields | {"__tensor__": False, "dtype": "|u1"}
    actual, expected = _cross(native, array)
    np.testing.assert_array_equal(actual, expected)
    for invalid in (array | {"dtype": "|O"}, {"__tensor__": False, "child": fields | {"shape": [3]}}):
        with pytest.raises(ValueError):
            native.decode_payload(msgspec.msgpack.encode(invalid))


@pytest.mark.parametrize(
    "patch",
    [
        {"shape": [-1]},
        {"shape": [True]},
        {"shape": [0]},
        {"shape": [1] * 65},
        {"shape": [2**63, 2**63]},
        {"shape": [0, 2**63], "data": b""},
        {"dtype": "__dict__"},
        {"dtype": "float32"},
        {"data": b""},
        {"data": "xx"},
        {"dtype": None},
        {"extra": True},
    ],
)
def test_invalid_tensor_metadata(native, patch):
    fields = {"__tensor__": True, "dtype": "bfloat16", "shape": [1], "data": b"\0\0"}
    with pytest.raises(ValueError):
        native.decode_payload(msgspec.msgpack.encode(fields | patch))


@pytest.mark.parametrize("dtype", ["|O", "|V8", "<i4", "(3,)i1", "__class__"])
def test_invalid_numpy_metadata(native, dtype):
    fields = {"__ndarray__": True, "dtype": dtype, "shape": [1], "data": b"\0" * 8}
    with pytest.raises(ValueError):
        native.decode_payload(msgspec.msgpack.encode(fields))


@pytest.mark.parametrize(
    "mode, shape",
    [("RGB", [1, 1, 4]), ("RGBA", [1, 1]), ("unknown", [2, 2]), ("L", [0, 2**28])],
)
def test_invalid_image_metadata(native, mode, shape):
    fields = {"__pil_image__": True, "mode": mode, "shape": shape, "data": b"\0" * (4 if shape[0] else 0)}
    with pytest.raises(ValueError):
        native.decode_payload(msgspec.msgpack.encode(fields))


def test_oversized_broadcast_is_rejected_before_materialization(native):
    for array in (torch.zeros(1).expand(1 << 30), np.broadcast_to(np.zeros(1), (1 << 30,))):
        with pytest.raises(ValueError, match="byte limit"):
            native.encode_payload(array)


def test_unsupported_objects_and_cycles(native):
    for bad in (np.array([object()]), np.dtype("u1"), object()):
        with pytest.raises(TypeError):
            native.encode_payload(bad)
    for bad in (2**64, -(2**63) - 1):
        with pytest.raises(OverflowError):
            native.encode_payload(bad)
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError):
        native.encode_payload(cycle)
