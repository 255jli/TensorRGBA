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

  async function packFile(file, onProgress = () => {}) {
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
        version: 1,
        name: file.name,
        size: bytes.length,
        side,
        sha256,
        order: "morton",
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

    try {
      const rowBytes = side * 4;
      for (let y = 0; y < side; y++) {
        const scanline = new Uint8Array(rowBytes + 1);
        scanline[0] = 1;
        for (let x = 0; x < side; x++) {
          const sourceOffset = mortonIndex(x, y) * 4;
          if (sourceOffset >= bytes.length) continue;
          const count = Math.min(4, bytes.length - sourceOffset);
          for (let byte = 0; byte < count; byte++) {
            scanline[1 + x * 4 + byte] = bytes[sourceOffset + byte];
          }
        }
        for (let index = rowBytes - 1; index >= 0; index--) {
          const current = index + 1;
          const left = index >= 4 ? scanline[current - 4] : 0;
          scanline[current] = (scanline[current] - left) & 0xff;
        }
        await writer.write(scanline);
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
