const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const vm = require("node:vm");

const root = path.resolve(__dirname, "../..");
const runnerPath = path.join(root, "examples", "onnx_runner", "index.html");

function createElement() {
  return {
    handlers: new Map(),
    disabled: false,
    className: "",
    value: "wasm",
    files: [],
    addEventListener(name, callback) {
      const callbacks = this.handlers.get(name) || [];
      callbacks.push(callback);
      this.handlers.set(name, callbacks);
    },
    async fire(name) {
      for (const callback of this.handlers.get(name) || []) {
        await callback({ preventDefault() {} });
      }
    },
    appendChild() {},
    replaceChildren() {},
    setAttribute() {},
    querySelector() {
      return { disabled: false };
    },
    click() {},
  };
}

async function main(backend) {
  const html = await readFile(runnerPath, "utf8");
  assert.doesNotMatch(
    html,
    /[\u0400-\u04ff]/,
    "runner interface should be English",
  );
  assert.match(html, /Select the model PNG/);
  assert.match(html, /does not save a separate ONNX file/);
  assert.match(html, /Load the model from the PNG/);
  assert.match(html, /Test the model and inspect its output tensor/);
  const inlineScript = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const ids = [
    "diagnostics",
    "pngInput",
    "inspectButton",
    "loadButton",
    "runButton",
    "templateButton",
    "backend",
    "modelInfo",
    "runtimeStatus",
    "inputs",
    "output",
  ];
  const elements = new Map(ids.map((id) => [id, createElement()]));
  elements.get("backend").value = backend;
  const output = {};
  const ort = {
    env: { wasm: {} },
    InferenceSession: {
      async create() {
        return {
          inputMetadata: [
            { name: "input", type: "float32", shape: [1, 3], isTensor: true },
          ],
          inputNames: ["input"],
          outputNames: ["output"],
          async run() {
            return {
              output: { data: Float32Array.of(0), dims: [1], type: "float32" },
            };
          },
          async release() {},
        };
      },
    },
    Tensor: class {},
  };
  const window = {
    TensorRGBAContainer: {
      async restore() {
        return {
          bytes: Uint8Array.of(1, 2, 3),
          name: "example.onnx",
          digest: "a".repeat(64),
        };
      },
    },
  };
  const document = {
    head: {
      appendChild(script) {
        window.ort = ort;
        script.onload();
      },
    },
    getElementById(id) {
      return elements.get(id);
    },
    createElement() {
      return createElement();
    },
  };
  const context = vm.createContext({
    Array,
    ArrayBuffer,
    BigInt,
    BigInt64Array,
    BigUint64Array,
    Blob,
    DataView,
    Error,
    Float32Array,
    Float64Array,
    Int8Array,
    Int16Array,
    Int32Array,
    JSON,
    Math,
    Number,
    Object,
    Promise,
    RegExp,
    String,
    TextDecoder,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    URL: {
      createObjectURL(blob) {
        output.blob = blob;
        return "blob:test";
      },
      revokeObjectURL() {},
    },
    WebAssembly,
    confirm: () => true,
    document,
    navigator: {
      deviceMemory: 8,
      gpu:
        backend === "webgpu"
          ? {
              async requestAdapter() {
                return { limits: { maxBufferSize: 1_073_741_824 } };
              },
            }
          : null,
    },
    performance,
    self: { crossOriginIsolated: false },
    setTimeout(callback) {
      queueMicrotask(callback);
      return 0;
    },
    window,
  });
  vm.runInContext(inlineScript, context, { filename: runnerPath });
  await vm.runInContext("inspectEnvironment()", context);

  const pngInput = elements.get("pngInput");
  pngInput.files = [{ name: "example.png", size: 128 }];
  await pngInput.fire("change");
  await elements.get("inspectButton").fire("click");
  await elements.get("loadButton").fire("click");
  await elements.get("templateButton").fire("click");

  assert.ok(output.blob, "template download should create an HTML file");
  const generated = await output.blob.text();
  assert.match(generated, /executionProviders: \[BACKEND\]/);
  assert.match(
    generated,
    backend === "webgpu" ? /ort\.webgpu\.min\.js/ : /ort\.min\.js/,
  );
  assert.match(generated, new RegExp(`BACKEND = "${backend}"`));
  assert.match(generated, /52428800/);
  assert.match(
    generated,
    /Zero-input output is not a meaningful task prediction/,
  );

  const inlineScripts = [
    ...generated.matchAll(/<script>([\s\S]*?)<\/script>/g),
  ];
  assert.equal(
    inlineScripts.length,
    1,
    "generated template has one inline script",
  );
  const syntax = spawnSync("node", ["--check", "-"], {
    input: inlineScripts[0][1],
    encoding: "utf8",
  });
  assert.equal(syntax.status, 0, syntax.stderr);
}

main("wasm")
  .then(() => main("webgpu"))
  .catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
