# Native Omni payload codec

The extension exposes `_omni_shm.encode_payload(value) -> bytes` and
`_omni_shm.decode_payload(frame) -> object`. A Rust transport can call
`codec::encode` and `codec::decode` directly with a Rust vector or byte slice.
The standalone functions leave the Python and transport-only worker paths
unchanged.

## Wire contract

Both directions use the connector's existing MessagePack records. The Rust
implementation uses `rmp` for the wire and PyO3 to access model objects.
It accepts nested maps, sequences, scalars, bytes, slices, dataclasses and
the model's field-based structs. Integer layer keys remain integers. Struct
defaults, request and completion fields, log probabilities and legacy nested
stage outputs follow the Python wire. Lists and tuples decode as lists in
value position. Map keys may be scalars or recursively nested tuples. Other
hashable objects such as tensors and frozen sets could become unhashable or
collide on decode and are rejected during encoding.

- Torch tensors use `__tensor__`, a dtype name, shape and contiguous bytes.
  Scalar, empty, strided and bfloat16 inputs retain their dtype and shape.
  The receiver copies into aligned, writable CPU storage owned by torch.
- NumPy arrays use `__ndarray__` and a scalar `dtype.str`. Reconstructed
  arrays use a read-only bytes owner. Object and void dtypes are rejected.
- PIL images use `__pil_image__` and the existing uint8 pixel representation.
  The mode must agree with the channel count. This representation does not
  carry a palette or EXIF metadata. Bit-packed mode `1` is rejected on both
  sides because its unpacked pixels cannot be reliably reconstructed by the
  legacy byte-oriented image decoder.

The producer finishes device-to-host conversion before exporting buffers.
Keep source values stable until encoding returns. Buffer exports pin their
owners. Rust computes the layout and reserves byte ranges with the GIL
released, then copies each contiguous byte view directly into the final
frame while attached. Decoding parses borrowed bytes with the GIL released
and constructs receiver objects while attached. Mutable wire inputs are
copied first. No receiver tensor borrows a frame or shared-memory mapping.

The codec limits a frame to 1 GiB, 1,048,576 nodes, 64 nesting levels and
64 dimensions per array. The encoder conservatively budgets up to nine bytes
per node in addition to text and binary data. The parser charges a container's
children before reserving storage and checks typed sizes before allocation.
Unsupported encodings, duplicate keys, truncation and trailing bytes raise
errors. A transport must treat a decode failure after a destructive read
as terminal for that transfer.

## Verify

Follow the [extension build instructions](native-shm.md#build-and-verify)
with the checked-in Cargo lockfile. From the repository root, verify extension
discovery before running the tests so a missing module cannot hide coverage.

```sh
python -c 'from _omni_shm import encode_payload, decode_payload'
python -m pytest -q tests/worker/test_rust_payload_codec.py tests/worker/test_connector_replay.py
```

The tests compare encoded bytes, run cross-language decoding, replay
Thinker processor outputs, check malformed frames and verify storage lifetime.
The replay uses small synthetic hidden layers. It makes no performance claim.
