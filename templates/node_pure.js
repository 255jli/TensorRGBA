#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const crypto = require("node:crypto");

const SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const MAX_SIDE = 16_384;
const MAX_BYTES = 50 * 1024 * 1024;
const MAX_PNG_BYTES = 75 * 1024 * 1024;
const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  let crc = value;
  for (let bit = 0; bit < 8; bit++) {
    crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
  }
  return crc >>> 0;
});
const mortonByte = Uint32Array.from({ length: 256 }, (_, value) => {
  let spread = 0;
  for (let bit = 0; bit < 8; bit++) {
    spread |= ((value >>> bit) & 1) << (bit * 2);
  }
  return spread;
});

function mortonIndex(x, y) {
  return (
    mortonByte[x & 0xff] |
    (mortonByte[y & 0xff] << 1) |
    (mortonByte[(x >>> 8) & 0x3f] << 16) |
    (mortonByte[(y >>> 8) & 0x3f] << 17)
  );
}

function crc32(data) {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc = crcTable[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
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
  const row = Buffer.from(scanline.subarray(1));
  for (let index = 0; index < row.length; index++) {
    const left = index >= 4 ? row[index - 4] : 0;
    const above = previous ? previous[index] : 0;
    const upperLeft = previous && index >= 4 ? previous[index - 4] : 0;
    if (filter === 1) row[index] = (row[index] + left) & 0xff;
    else if (filter === 2) row[index] = (row[index] + above) & 0xff;
    else if (filter === 3)
      row[index] = (row[index] + ((left + above) >> 1)) & 0xff;
    else if (filter === 4)
      row[index] = (row[index] + paeth(left, above, upperLeft)) & 0xff;
    else if (filter !== 0) throw new Error(`Unsupported PNG filter ${filter}`);
  }
  return row;
}

function decodeContainer(png) {
  if (png.length > MAX_PNG_BYTES) {
    throw new Error("The Node template limit is 75 MiB per PNG");
  }
  if (!png.subarray(0, 8).equals(SIGNATURE)) {
    throw new Error("Invalid PNG signature");
  }
  let offset = 8;
  let width = 0;
  let height = 0;
  let metadata = null;
  const idat = [];
  let endedIdat = false;
  let sawIend = false;

  while (offset + 12 <= png.length) {
    const size = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    const start = offset + 8;
    const end = start + size;
    if (end + 4 > png.length) throw new Error("Truncated PNG chunk");
    const payload = png.subarray(start, end);
    const crcInput = png.subarray(offset + 4, end);
    if (crc32(crcInput) !== png.readUInt32BE(end)) {
      throw new Error(`CRC mismatch in ${type}`);
    }
    if (offset === 8 && type !== "IHDR")
      throw new Error("PNG must start with IHDR");

    if (type === "IHDR") {
      if (width || size !== 13) throw new Error("Invalid IHDR");
      width = payload.readUInt32BE(0);
      height = payload.readUInt32BE(4);
      if (
        !width ||
        width !== height ||
        width > MAX_SIDE ||
        (width & (width - 1)) !== 0 ||
        width * height * 4 > 64 * 1024 * 1024 ||
        payload[8] !== 8 ||
        payload[9] !== 6 ||
        payload[10] !== 0 ||
        payload[11] !== 0 ||
        payload[12] !== 0
      ) {
        throw new Error("Unsupported PNG dimensions or format");
      }
    } else if (type === "trGB") {
      if (metadata || idat.length || size > 1024 * 1024) {
        throw new Error("Invalid trGB metadata placement");
      }
      metadata = JSON.parse(payload.toString("utf8"));
    } else if (type === "IDAT") {
      if (endedIdat || !width || !metadata) throw new Error("Unexpected IDAT");
      idat.push(payload);
    } else if (type === "IEND") {
      if (size !== 0 || !idat.length) throw new Error("Invalid IEND");
      sawIend = true;
      offset = end + 4;
      break;
    } else {
      const isCritical = (png[offset + 4] & 0x20) === 0;
      if (isCritical) throw new Error(`Unsupported critical chunk: ${type}`);
      if (idat.length) endedIdat = true;
    }
    if (idat.length && type !== "IDAT") endedIdat = true;
    offset = end + 4;
  }

  if (!sawIend || offset !== png.length || !metadata) {
    throw new Error("Incomplete TensorRGBA PNG");
  }
  const version = metadata.version;
  const order =
    version === 1 && metadata.order === undefined
      ? "morton"
      : metadata.order;
  if (
    ![1, 2].includes(version) ||
    !["morton", "row"].includes(order) ||
    (version === 1 && order !== "morton") ||
    metadata.side !== width ||
    !Number.isSafeInteger(metadata.size) ||
    metadata.size < 0 ||
    metadata.size > Math.min(MAX_BYTES, width * height * 4) ||
    typeof metadata.name !== "string" ||
    !/^[0-9a-f]{64}$/.test(metadata.sha256)
  ) {
    throw new Error("Unsupported or invalid TensorRGBA metadata");
  }
  metadata.order = order;

  const scanlines = zlib.inflateSync(Buffer.concat(idat), {
    maxOutputLength: height * (width * 4 + 1),
  });
  if (scanlines.length !== height * (width * 4 + 1)) {
    throw new Error("PNG decompressed data length mismatch");
  }
  const restored = Buffer.alloc(metadata.size);
  const rowBytes = width * 4;
  let previous = null;
  for (let y = 0; y < height; y++) {
    const offset = y * (rowBytes + 1);
    const row = unfilter(
      scanlines.subarray(offset, offset + rowBytes + 1),
      previous,
    );
    for (let x = 0; x < width; x++) {
      const pixelIndex =
        metadata.order === "row" ? y * width + x : mortonIndex(x, y);
      const destination = pixelIndex * 4;
      if (destination < restored.length) {
        row.copy(
          restored,
          destination,
          x * 4,
          x * 4 + Math.min(4, restored.length - destination),
        );
      }
    }
    previous = row;
  }
  const digest = crypto.createHash("sha256").update(restored).digest("hex");
  if (digest !== metadata.sha256) throw new Error("SHA-256 mismatch");
  return { bytes: restored, metadata, digest };
}

function runModelSpecific(_bytes) {
  throw new Error(
    "No universal model runtime is included. Implement inference for the exact architecture and file format.",
  );
}

function main() {
  const [, , inputPath, outputPath] = process.argv;
  if (!inputPath || !outputPath) {
    throw new Error("Usage: node node_pure.js <input.png> <restored-file>");
  }
  if (fs.statSync(inputPath).size > MAX_PNG_BYTES) {
    throw new Error("The Node template limit is 75 MiB per PNG.");
  }
  const { bytes, metadata, digest } = decodeContainer(
    fs.readFileSync(inputPath),
  );
  fs.writeFileSync(outputPath, bytes, { flag: "wx" });
  console.log(`Restored ${metadata.name} to ${path.resolve(outputPath)}`);
  console.log(`SHA-256 verified: ${digest}`);
  console.log(
    "This template restores bytes; add model-specific inference separately.",
  );
}

if (require.main === module) {
  try {
    main();
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}

module.exports = { decodeContainer, runModelSpecific };
