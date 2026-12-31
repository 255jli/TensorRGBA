(function () {
  "use strict";

  const MAX_FILE_BYTES = 50 * 1024 * 1024;
  const MAX_SIDE = 16_384;
  const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

  const mortonByte = Uint32Array.from({ length: 256 }, (_, value) => {
    let spread = 0;
    for (let bit = 0; bit < 8; bit++) {
      spread |= ((value >>> bit) & 1) << (bit * 2);
    }
    return spread;
  });

  const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
    let crc = value;
    for (let bit = 0; bit < 8; bit++) {
      crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
    }
    return crc >>> 0;
  });

  function mortonIndex(x, y) {
    return (
      mortonByte[x & 0xff] |
      (mortonByte[y & 0xff] << 1) |
      (mortonByte[(x >>> 8) & 0x3f] << 16) |
      (mortonByte[(y >>> 8) & 0x3f] << 17)
    );
  }

  function yieldToBrowser() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  async function crc32(parts) {
    let crc = 0xffffffff;
    let processed = 0;
    for (const bytes of parts) {
      for (let index = 0; index < bytes.length; index++) {
        crc = crcTable[(crc ^ bytes[index]) & 0xff] ^ (crc >>> 8);
        processed++;
        if (processed % (1024 * 1024) === 0) await yieldToBrowser();
      }
    }
    return (crc ^ 0xffffffff) >>> 0;
  }

  async function makeChunk(type, data) {
    const typeBytes = new TextEncoder().encode(type);
    const output = new Uint8Array(data.length + 12);
    const view = new DataView(output.buffer);
    view.setUint32(0, data.length);
    output.set(typeBytes, 4);
    output.set(data, 8);
    view.setUint32(8 + data.length, await crc32([typeBytes, data]));
    return output;
  }

  async function sha256Hex(bytes) {
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), (byte) =>
      byte.toString(16).padStart(2, "0"),
    ).join("");
  }

  function formatBytes(size) {
    const kibibytes = Math.round(size / 1024)
      .toString()
      .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
    return `${(size / (1024 * 1024)).toFixed(3)} MiB / ${kibibytes} KiB`;
  }

  function sideForSize(size) {
    const pixels = Math.max(1, Math.ceil(size / 4));
    let side = 1;
    while (side * side < pixels) side *= 2;
    if (side > MAX_SIDE) {
      throw new Error(
        `The file needs PNG dimensions above ${MAX_SIDE}x${MAX_SIDE}.`,
      );
    }
    return side;
  }

  function filterRow(row, previous) {
    let bestScore = Infinity;
    let bestRow = null;
    for (let filter = 0; filter <= 4; filter++) {
      const filtered = new Uint8Array(row.length + 1);
      filtered[0] = filter;
      let score = 0;
      for (let index = 0; index < row.length; index++) {
        const left = index >= 4 ? row[index - 4] : 0;
        const above = previous ? previous[index] : 0;
        const upperLeft = previous && index >= 4 ? previous[index - 4] : 0;
        let predictor = 0;
        if (filter === 1) {
          predictor = left;
        } else if (filter === 2) {
          predictor = above;
        } else if (filter === 3) {
          predictor = Math.floor((left + above) / 2);
        } else if (filter === 4) {
          predictor = paeth(left, above, upperLeft);
        }
        const residual = (row[index] - predictor) & 0xff;
        filtered[index + 1] = residual;
        score += Math.abs(residual < 128 ? residual : residual - 256);
      }
      if (score < bestScore) {
        bestScore = score;
        bestRow = filtered;
      }
    }
    return bestRow;
  }

  function paeth(left, above, upperLeft) {
    const estimate = left + above - upperLeft;
    const leftDistance = Math.abs(estimate - left);
    const aboveDistance = Math.abs(estimate - above);
    const upperLeftDistance = Math.abs(estimate - upperLeft);
    if (leftDistance <= aboveDistance && leftDistance <= upperLeftDistance) {
      return left;
    }
    return aboveDistance <= upperLeftDistance ? above : upperLeft;
  }

  async function packFile(file, order = "morton", onProgress = () => {}) {
    if (order !== "morton" && order !== "row") {
      throw new Error("Order must be 'morton' or 'row'.");
    }
    if (file.size > MAX_FILE_BYTES) {
      throw new Error("The browser packer limit is 50 MiB.");
    }
    if (typeof CompressionStream === "undefined") {
      throw new Error("This browser does not support CompressionStream.");
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    const side = sideForSize(bytes.length);
    const sha256 = await sha256Hex(bytes);
    const metadata = new TextEncoder().encode(
      JSON.stringify({
        version: 2,
        name: file.name,
        size: bytes.length,
        side,
        sha256,
        order,
      }),
    );
    const ihdr = new Uint8Array(13);
    const ihdrView = new DataView(ihdr.buffer);
    ihdrView.setUint32(0, side);
    ihdrView.setUint32(4, side);
    ihdr.set([8, 6, 0, 0, 0], 8);

    onProgress(`Encoding ${file.name} (${formatBytes(file.size)})…`);
    const compressor = new CompressionStream("deflate");
    const writer = compressor.writable.getWriter();
    const parts = [PNG_SIGNATURE, await makeChunk("IHDR", ihdr)];
    parts.push(await makeChunk("trGB", metadata));
    const readerTask = (async () => {
      const reader = compressor.readable.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(await makeChunk("IDAT", value));
      }
    })();

    let previous = null;
    try {
      const rowBytes = side * 4;
      for (let y = 0; y < side; y++) {
        const row = new Uint8Array(rowBytes);
        for (let x = 0; x < side; x++) {
          const pixelIndex = order === "row" ? y * side + x : mortonIndex(x, y);
          const sourceOffset = pixelIndex * 4;
          if (sourceOffset >= bytes.length) continue;
          const count = Math.min(4, bytes.length - sourceOffset);
          for (let byte = 0; byte < count; byte++) {
            row[x * 4 + byte] = bytes[sourceOffset + byte];
          }
        }
        const scanline = filterRow(row, previous);
        await writer.write(scanline);
        previous = row;
        if (y % 32 === 0) {
          onProgress(`Encoding PNG rows ${y + 1}/${side}…`);
          await yieldToBrowser();
        }
      }
      await writer.close();
      await readerTask;
    } catch (error) {
      await writer.abort(error).catch(() => {});
      throw error;
    }

    parts.push(await makeChunk("IEND", new Uint8Array()));
    return {
      blob: new Blob(parts, { type: "image/png" }),
      sourceSha256: sha256,
    };
  }

  window.TensorRGBAEncoder = Object.freeze({
    packFile,
    sideForSize,
  });
})();
