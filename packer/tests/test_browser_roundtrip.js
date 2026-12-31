const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const { readFile, mkdtemp, rm, writeFile } = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const vm = require("node:vm");
const { createHash } = require("node:crypto");
const { webcrypto } = require("node:crypto");
const zlib = require("node:zlib");

const root = path.resolve(__dirname, "../..");
const pythonPacker = path.join(root, "packer", "packer.py");
const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  let crc = value;
  for (let bit = 0; bit < 8; bit++) {
    crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
  }
  return crc >>> 0;
});

function crc32(data) {
  let crc = 0xffffffff;
  for (const byte of data) crc = crcTable[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

function trgbMetadata(png) {
  let offset = 8;
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    if (type === "trGB") {
      return JSON.parse(png.toString("utf8", offset + 8, offset + 8 + length));
    }
    offset += length + 12;
  }
  throw new Error("PNG has no trGB chunk");
}

function rewriteAsV1(png, omitOrder = false) {
  const chunks = [png.subarray(0, 8)];
  let offset = 8;
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.subarray(offset + 4, offset + 8);
    const payload = png.subarray(offset + 8, offset + 8 + length);
    if (type.toString("ascii") === "trGB") {
      const metadata = JSON.parse(payload.toString("utf8"));
      metadata.version = 1;
      if (omitOrder) delete metadata.order;
      const nextPayload = Buffer.from(JSON.stringify(metadata));
      const body = Buffer.concat([type, nextPayload]);
      const chunk = Buffer.alloc(nextPayload.length + 12);
      chunk.writeUInt32BE(nextPayload.length, 0);
      body.copy(chunk, 4);
      chunk.writeUInt32BE(crc32(body), nextPayload.length + 8);
      chunks.push(chunk);
    } else {
      chunks.push(png.subarray(offset, offset + length + 12));
    }
    offset += length + 12;
  }
  return Buffer.concat(chunks);
}

function paeth(left, above, upperLeft) {
  const estimate = left + above - upperLeft;
  const distances = [
    Math.abs(estimate - left),
    Math.abs(estimate - above),
    Math.abs(estimate - upperLeft),
  ];
  return [left, above, upperLeft][distances.indexOf(Math.min(...distances))];
}

function unfilter(scanline, previous) {
  const filter = scanline[0];
  const row = Uint8Array.from(scanline.subarray(1));
  for (let index = 0; index < row.length; index++) {
    const left = index >= 4 ? row[index - 4] : 0;
    const above = previous ? previous[index] : 0;
    const upperLeft = previous && index >= 4 ? previous[index - 4] : 0;
    let predictor = 0;
    if (filter === 1) predictor = left;
    else if (filter === 2) predictor = above;
    else if (filter === 3) predictor = Math.floor((left + above) / 2);
    else if (filter === 4) predictor = paeth(left, above, upperLeft);
    row[index] = (row[index] + predictor) & 0xff;
  }
  return row;
}

function filterScore(row, previous, filter) {
  let score = 0;
  for (let index = 0; index < row.length; index++) {
    const left = index >= 4 ? row[index - 4] : 0;
    const above = previous ? previous[index] : 0;
    const upperLeft = previous && index >= 4 ? previous[index - 4] : 0;
    let predictor = 0;
    if (filter === 1) predictor = left;
    else if (filter === 2) predictor = above;
    else if (filter === 3) predictor = Math.floor((left + above) / 2);
    else if (filter === 4) predictor = paeth(left, above, upperLeft);
    const residual = (row[index] - predictor) & 0xff;
    score += Math.abs(residual < 128 ? residual : residual - 256);
  }
  return score;
}

function assertOptimalFilters(png) {
  let width = 0;
  const idat = [];
  let offset = 8;
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    const payload = png.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") width = payload.readUInt32BE(0);
    if (type === "IDAT") idat.push(payload);
    offset += length + 12;
  }
  const scanlines = zlib.inflateSync(Buffer.concat(idat));
  const rowBytes = width * 4;
  let previous = null;
  for (let y = 0; y < width; y++) {
    const scanline = scanlines.subarray(
      y * (rowBytes + 1),
      (y + 1) * (rowBytes + 1),
    );
    const filter = scanline[0];
    assert.ok(filter >= 0 && filter <= 4, "encoder uses a PNG filter 0-4");
    const row = unfilter(scanline, previous);
    const scores = Array.from({ length: 5 }, (_, candidate) =>
      filterScore(row, previous, candidate),
    );
    assert.equal(
      scores[filter],
      Math.min(...scores),
      `row ${y} uses a minimum-score PNG filter`,
    );
    previous = row;
  }
}

function createBrowserHarness() {
  const elements = new Map();
  for (const id of [
    "packDrop",
    "layoutSelect",
    "packInput",
    "packFile",
    "packButton",
    "downloadPngButton",
    "packedDetails",
    "pngDownloadName",
    "unpackDrop",
    "unpackInput",
    "unpackFile",
    "unpackButton",
    "downloadFileButton",
    "restoredDownloadName",
    "restoreDetails",
    "status",
    "sourceHashEntry",
    "sourceHashName",
    "sourceHashValue",
    "copySourceHash",
    "restoredHashEntry",
    "restoredHashName",
    "restoredHashValue",
    "copyRestoredHash",
    "hashPlaceholder",
  ]) {
    elements.set(id, {
      handlers: new Map(),
      value: id === "layoutSelect" ? "morton" : "",
      files: [],
      textContent: "",
      children: [],
      hidden: false,
      classList: {
        add() {},
        remove() {},
      },
      addEventListener(name, callback) {
        this.handlers.set(name, callback);
      },
      appendChild(child) {
        this.children.push(child);
      },
      replaceChildren() {
        this.children = [];
      },
      click() {},
    });
  }

  let downloadedBlob = null;
  let downloadedFilename = null;
  const document = {
    getElementById(id) {
      return elements.get(id);
    },
    createElement(tagName) {
      return {
        tagName,
        children: [],
        appendChild(child) {
          this.children.push(child);
        },
        click() {},
        set download(filename) {
          downloadedFilename = filename;
        },
      };
    },
  };
  const URL = {
    createObjectURL(blob) {
      downloadedBlob = blob;
      return "blob:test";
    },
    revokeObjectURL() {},
  };
  const fs = require("node:fs");
  let copiedText = "";
  const context = vm.createContext({
    Blob,
    CompressionStream,
    DataView,
    DecompressionStream,
    Error,
    JSON,
    Math,
    Number,
    Promise,
    RegExp,
    String,
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Uint32Array,
    URL,
    crypto: webcrypto,
    navigator: {
      clipboard: {
        async writeText(value) {
          copiedText = value;
        },
      },
    },
    document,
    window: {},
    setTimeout(callback) {
      queueMicrotask(callback);
      return 0;
    },
  });
  vm.runInContext(
    fs.readFileSync(path.join(root, "packer", "encoder.js"), "utf8"),
    context,
    { filename: path.join(root, "packer", "encoder.js") },
  );
  vm.runInContext(
    fs.readFileSync(path.join(root, "packer", "container.js"), "utf8"),
    context,
    { filename: path.join(root, "packer", "container.js") },
  );
  vm.runInContext(
    fs.readFileSync(path.join(root, "packer", "app.js"), "utf8"),
    context,
    { filename: path.join(root, "packer", "app.js") },
  );
  return {
    elements,
    getDownloadedBlob: () => downloadedBlob,
    getDownloadedFilename: () => downloadedFilename,
    getCopiedText: () => copiedText,
  };
}

function python(args) {
  const result = spawnSync("python", [pythonPacker, ...args], {
    cwd: root,
    encoding: "utf8",
  });
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return result.stdout;
}

function node(args) {
  const result = spawnSync("node", args, {
    cwd: root,
    encoding: "utf8",
  });
  assert.equal(result.status, 0, result.stderr || result.stdout);
}

async function click(element, name = "click") {
  await element.handlers.get(name)({ preventDefault() {} });
}

async function main() {
  const tempDir = await mkdtemp(path.join(os.tmpdir(), "tensorrgba-browser-"));
  try {
    const sourceBytes = Uint8Array.from(
      { length: 8197 },
      (_, index) => (index * 31 + 9) & 0xff,
    );
    const sourcePath = path.join(tempDir, "browser-input.bin");
    const browserPngPath = path.join(tempDir, "browser-packed.png");
    const pythonPngPath = path.join(tempDir, "python-packed.png");
    const pythonRowPngPath = path.join(tempDir, "python-row-packed.png");
    const legacyPngPath = path.join(tempDir, "legacy-v1.png");
    const browserRestoredPath = path.join(tempDir, "browser-restored.bin");
    const nodeRestoredPath = path.join(tempDir, "node-restored.bin");
    const legacyRestoredPath = path.join(tempDir, "legacy-restored.bin");
    await writeFile(sourcePath, sourceBytes);

    const harness = createBrowserHarness();
    const { elements } = harness;
    const packInput = elements.get("packInput");
    packInput.files = [
      Object.assign(new Blob([sourceBytes]), {
        name: "browser-input.bin",
      }),
    ];
    await click(packInput, "change");
    assert.equal(
      elements.get("pngDownloadName").value,
      "browser-input.png",
      "the default packed PNG name should not repeat the source extension",
    );
    elements.get("layoutSelect").value = "row";
    await click(elements.get("packButton"));
    const expectedSha256 = createHash("sha256")
      .update(sourceBytes)
      .digest("hex");
    assert.match(
      elements.get("status").textContent,
      /File packed successfully/,
      "browser packer should report a successful pack",
    );
    assert.equal(
      elements.get("sourceHashValue").textContent,
      expectedSha256,
      "browser packer should display the source SHA-256 in its hash panel",
    );
    assert.equal(
      elements.get("sourceHashName").textContent,
      "browser-input.bin",
      "browser packer should label the source hash with its filename",
    );
    await click(elements.get("copySourceHash"));
    assert.equal(
      harness.getCopiedText(),
      expectedSha256,
      "the source hash copy control should copy the displayed value",
    );
    elements.get("pngDownloadName").value = "renamed-container.png";
    await click(elements.get("pngDownloadName"), "input");
    assert.match(
      elements.get("packedDetails").textContent,
      /^renamed-container\.png \(/,
      "the packed-file details should follow the editable download name",
    );
    await click(elements.get("downloadPngButton"));
    assert.equal(
      harness.getDownloadedFilename(),
      "renamed-container.png",
      "the download should use the edited filename",
    );
    const browserPng = harness.getDownloadedBlob();
    assert.ok(browserPng, "browser packer should produce a PNG");
    const browserPngBytes = Buffer.from(await browserPng.arrayBuffer());
    assert.deepEqual(
      { version: trgbMetadata(browserPngBytes).version, order: trgbMetadata(browserPngBytes).order },
      { version: 2, order: "row" },
      "browser packer should write v2 metadata with the selected row layout",
    );
    assertOptimalFilters(browserPngBytes);
    await writeFile(
      browserPngPath,
      browserPngBytes,
    );

    python(["unpack", browserPngPath, browserRestoredPath]);
    assert.deepEqual(
      await readFile(browserRestoredPath),
      Buffer.from(sourceBytes),
      "Python should unpack the browser-generated PNG",
    );

    node([
      path.join(root, "templates", "node_pure.js"),
      browserPngPath,
      nodeRestoredPath,
    ]);
    assert.deepEqual(
      await readFile(nodeRestoredPath),
      Buffer.from(sourceBytes),
      "The Node template should unpack the browser-generated PNG",
    );

    const cliOutput = python(["pack", sourcePath, pythonPngPath]);
    const pythonPng = await readFile(pythonPngPath);
    assert.deepEqual(
      { version: trgbMetadata(pythonPng).version, order: trgbMetadata(pythonPng).order },
      { version: 2, order: "morton" },
      "Python CLI should default to v2 Morton layout",
    );
    assertOptimalFilters(pythonPng);
    assert.match(
      cliOutput,
      new RegExp(`Source SHA-256: ${expectedSha256}`),
      "Python CLI should display the source hash",
    );
    const unpackInput = elements.get("unpackInput");
    unpackInput.files = [
      Object.assign(new Blob([await readFile(pythonPngPath)]), {
        name: "python-packed.png",
      }),
    ];
    await click(unpackInput, "change");
    await click(elements.get("unpackButton"));
    assert.equal(
      elements.get("restoredHashValue").textContent,
      expectedSha256,
      "browser restore should display the verified SHA-256",
    );
    assert.equal(
      elements.get("restoreDetails").textContent,
      `browser-input.bin (0.008 MiB / 8 KiB)`,
      "browser restore should show the restored filename and size",
    );
    await click(elements.get("downloadFileButton"));
    const browserRestored = harness.getDownloadedBlob();
    assert.ok(
      browserRestored,
      "browser unpacker should produce a restored file",
    );
    assert.deepEqual(
      Buffer.from(await browserRestored.arrayBuffer()),
      Buffer.from(sourceBytes),
      "browser should unpack the Python-generated PNG",
    );

    python(["pack", sourcePath, pythonRowPngPath, "--order", "row"]);
    assert.equal(
      trgbMetadata(await readFile(pythonRowPngPath)).order,
      "row",
      "Python CLI should accept row layout selection",
    );
    const rowInput = elements.get("unpackInput");
    rowInput.files = [
      Object.assign(new Blob([await readFile(pythonRowPngPath)]), {
        name: "python-row-packed.png",
      }),
    ];
    await click(rowInput, "change");
    await click(elements.get("unpackButton"));
    await click(elements.get("downloadFileButton"));
    assert.equal(
      trgbMetadata(await readFile(pythonRowPngPath)).version,
      2,
      "Python row-layout output should use format version 2",
    );
    assert.deepEqual(
      Buffer.from(await harness.getDownloadedBlob().arrayBuffer()),
      Buffer.from(sourceBytes),
      "browser should unpack Python-generated row-layout PNGs",
    );

    await writeFile(legacyPngPath, rewriteAsV1(pythonPng));
    const legacyMetadata = trgbMetadata(await readFile(legacyPngPath));
    assert.equal(legacyMetadata.version, 1);
    assert.equal(legacyMetadata.order, "morton");
    python(["unpack", legacyPngPath, legacyRestoredPath]);
    assert.deepEqual(
      await readFile(legacyRestoredPath),
      Buffer.from(sourceBytes),
      "Python should restore legacy v1 Morton PNGs with an explicit order",
    );
    node([
      path.join(root, "templates", "node_pure.js"),
      legacyPngPath,
      path.join(tempDir, "legacy-node-restored.bin"),
    ]);
    const legacyInput = elements.get("unpackInput");
    legacyInput.files = [
      Object.assign(new Blob([await readFile(legacyPngPath)]), {
        name: "legacy-v1.png",
      }),
    ];
    await click(legacyInput, "change");
    await click(elements.get("unpackButton"));
    await click(elements.get("downloadFileButton"));
    assert.deepEqual(
      Buffer.from(await harness.getDownloadedBlob().arrayBuffer()),
      Buffer.from(sourceBytes),
      "browser should restore legacy v1 Morton PNGs with an explicit order",
    );

    const limitsHarness = createBrowserHarness();
    const limitsInput = limitsHarness.elements.get("packInput");
    limitsInput.files = [
      {
        name: "warning.bin",
        size: 20 * 1024 * 1024,
        async arrayBuffer() {
          throw new Error("Warning-only case must not be processed.");
        },
      },
    ];
    await click(limitsInput, "change");
    assert.match(
      limitsHarness.elements.get("packFile").textContent,
      /large file/,
      "the browser UI warns at 20 MiB",
    );

    limitsInput.files = [
      {
        name: "too-large.bin",
        size: 50 * 1024 * 1024 + 1,
        async arrayBuffer() {
          throw new Error("Oversized case must not be processed.");
        },
      },
    ];
    await click(limitsInput, "change");
    assert.equal(
      limitsHarness.elements.get("packButton").disabled,
      true,
      "the browser UI blocks files above 50 MiB",
    );
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
