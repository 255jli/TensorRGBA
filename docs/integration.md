# Integrating a model

TensorRGBA separates reversible file storage from model execution:

- Use [`packer/packer.py`](../packer/packer.py) or [`packer/index.html`](../packer/index.html)
  to store arbitrary bytes in the generic `trGB` PNG container and restore
  them with SHA-256 verification.
- Use model-specific code and a compatible runtime to execute restored model
  bytes. A file extension or a PNG container does not define an architecture.

## Choosing an execution path

| Model artifact | What is needed to run it                                                                                                   |
| -------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `.onnx`        | ONNX Runtime (or another ONNX runtime) with support for the graph's operators, opset, dtypes, and any external tensor data |
| `.pt`          | The matching PyTorch model definition or an exported executable graph; checkpoint contents vary                            |
| `.bin`         | Identify the exact producer and binary schema; `.bin` is not a model standard                                              |
| `.gguf`        | A runtime that supports the GGUF metadata and the specific model architecture                                              |

The browser ONNX demo uses ONNX Runtime Web. It can inspect tensor names,
shapes, and types, but it cannot infer image preprocessing, tokenization, or
task-specific output handling. Zero-filled input is only a smoke test.

## Running the examples locally

From the repository root, run `python -m http.server 8000` and open
`http://localhost:8000/`. This is a static file server for the pages and their
assets, not an inference server. The examples process model files in the
browser. The ONNX Runner fetches ONNX Runtime Web from jsDelivr; it does not
send the selected model bytes to that CDN.

## What goes into a `trGB` PNG

PNG is a sequence of typed chunks. TensorRGBA adds a custom ancillary chunk
named `trGB` that stores metadata (filename, original length, byte order, and
SHA-256). Version 2 supports Morton and row-major pixel layouts, while
decoders retain support for version 1 Morton files. The original file bytes
are placed in RGBA pixels in `IDAT`; the encoder selects a standard PNG filter
for each row before DEFLATE compression. This is not encryption, quantization,
or a model runtime.

The browser packer caps files at 50 MiB, input PNGs at 75 MiB, and decoded
pixels at 64 MiB. The 50 MiB cap is a conservative product limit, not a
benchmark-derived guarantee. Power-of-two dimensions can make a file of that
size occupy 64 MiB of decoded RGBA pixels, while the source, PNG, and
temporary buffers may coexist. Actual peak memory varies by browser and
device. These limits reduce risk; they cannot ensure an operation will fit
every device.

## Minimal browser starter

[`templates/browser_minimal.html`](../templates/browser_minimal.html) is a
plain-HTML scaffold for a model whose weights have already been exported as a
raw binary file. It demonstrates local file loading, a JSON input field, and
where to connect model-specific inference. It intentionally contains no CSS
and does not run a model until `runModelSpecific()` is implemented.

The starter does not decode `trGB` PNG containers or parse `.pt`, GGUF, or
other model formats. Restore a container first, then implement the exact
weight layout, preprocessing, forward pass, and output handling for the model.
The starter carries a copyright and SPDX license header. When redistributing
it, retain that header and include the project [`LICENSE`](../LICENSE) with
the distribution.

ONNX is not mandatory for a model-specific browser implementation. A custom
JavaScript loader and forward pass can read a known weight layout and run
without ONNX Runtime or WASM, but this is not generic and may be CPU-intensive.
The ONNX Runner uses ONNX Runtime Web because ONNX provides a portable graph
format with a browser runtime. A `.pt` or `.bin` file can be converted only
when its exact format, architecture, input/output behavior, and supported
operators are known; the repository does not provide a universal converter.

## Model-specific integration steps

1. Identify model code, version, architecture, parameter names, shapes, and
   dtypes from a trusted source.
2. Identify input preprocessing, dynamic dimensions, output semantics, and
   postprocessing.
3. Check operator/runtime support and whether the model depends on external
   files or custom operations.
4. Choose one execution target and use the closest starter in
   [`templates/`](../templates/).
5. Implement only the model-specific weight loader and inference path. Keep
   this separate from PNG packing and decoding.
6. Add tests against known input/output pairs and verify packed files restore
   byte-for-byte.

The starters intentionally do not claim to execute arbitrary `.pt`, `.bin`,
or `.gguf` files. Give [`llms.txt`](../llms.txt) to an AI assistant together
with the trusted model source and these format details; ask it to adapt a
template for that exact model.

## Resource and trust limits

The browser packer warns at 20 MiB and refuses files above 50 MiB. This limit
was not established by a device benchmark; see the explanation above. The ONNX
runner prompts before loading and running, and applies input tensor element
limits. These are safeguards, not guarantees: the browser cannot report
reliable free VRAM, and graph intermediates can require much more memory than
the ONNX file or input tensors.

Treat models as untrusted. Do not deserialize untrusted PyTorch pickle files
with unsafe settings. Do not automatically execute a selected model.

## Constrained-device direction

[`templates/esp32_weights.ino`](../templates/esp32_weights.ino) currently reads
an already-extracted raw little-endian float32 file and prints one value; it
does not decode a PNG or execute a neural network. A future direction is to
explore reading and processing PNG/model data in bounded-memory chunks on
devices such as ESP32. This is not implemented and would require a
model-specific inference path and hardware validation.

## Legacy example format

The existing MNIST, CIFAR-10, and classifier examples use a model-specific
`TRGBA001` header and hand-written inference code. Their exported PNGs are not
generic `trGB` file containers. The two formats serve different purposes and
are not interchangeable.
