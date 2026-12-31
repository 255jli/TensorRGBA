(function () {
  "use strict";

  const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const MAX_FILE_BYTES = 50 * 1024 * 1024;
  const MAX_SIDE = 16_384;
  const MAX_PIXEL_BYTES = 64 * 1024 * 1024;
  const MAX_PNG_BYTES = 75 * 1024 * 1024;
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

  function unfilterRow(scanline, previous) {
    const filter = scanline[0];
    const row = scanline.slice(1);
    for (let index = 0; index < row.length; index++) {
      const left = index >= 4 ? row[index - 4] : 0;
      const above = previous ? previous[index] : 0;
      const upperLeft = previous && index >= 4 ? previous[index - 4] : 0;
      if (filter === 1) {
        row[index] = (row[index] + left) & 0xff;
      } else if (filter === 2) {
        row[index] = (row[index] + above) & 0xff;
      } else if (filter === 3) {
        row[index] = (row[index] + Math.floor((left + above) / 2)) & 0xff;
      } else if (filter === 4) {
        row[index] = (row[index] + paeth(left, above, upperLeft)) & 0xff;
      } else if (filter !== 0) {
        throw new Error(`Unsupported PNG filter ${filter}.`);
      }
    }
    return row;
  }

  function safeFilename(name) {
    const leaf = name.replaceAll("\\", "/").split("/").pop();
    const safe = leaf.replace(/[\u0000-\u001f\u007f]/g, "_").trim();
    return safe || "restored.bin";
  }

  async function parseContainer(file) {
    if (file.size > MAX_PNG_BYTES) {
      throw new Error("The browser unpacker limit is 75 MiB per PNG.");
    }
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser does not support DecompressionStream.");
    }
    const png = new Uint8Array(await file.arrayBuffer());
    if (
      png.length < 8 ||
      !PNG_SIGNATURE.every((byte, index) => png[index] === byte)
    ) {
      throw new Error("Invalid PNG signature.");
    }

    const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
    let offset = 8;
    let width = 0;
    let height = 0;
    let metadata = null;
    let sawIdat = false;
    let endedIdat = false;
    let sawIend = false;
    const idatChunks = [];

    while (offset + 12 <= png.length) {
      const length = view.getUint32(offset);
      const typeBytes = png.subarray(offset + 4, offset + 8);
      const type = String.fromCharCode(...typeBytes);
      const dataStart = offset + 8;
      const dataEnd = dataStart + length;
      const crcEnd = dataEnd + 4;
      if (dataEnd < dataStart || crcEnd > png.length) {
        throw new Error("Truncated or invalid PNG chunk.");
      }
      const data = png.subarray(dataStart, dataEnd);
      const actualCrc = await crc32([typeBytes, data]);
      if (actualCrc !== view.getUint32(dataEnd)) {
        throw new Error(`CRC mismatch in ${type} chunk.`);
      }
      if (offset === 8 && type !== "IHDR") {
        throw new Error("PNG must start with IHDR.");
      }
      offset = crcEnd;

      if (type === "IHDR") {
        if (width || length !== 13) throw new Error("Invalid PNG IHDR.");
        width = view.getUint32(dataStart);
        height = view.getUint32(dataStart + 4);
        const depth = png[dataStart + 8];
        const colorType = png[dataStart + 9];
        if (
          !width ||
          width !== height ||
          width > MAX_SIDE ||
          (width & (width - 1)) !== 0 ||
          width * height * 4 > MAX_PIXEL_BYTES ||
          depth !== 8 ||
          colorType !== 6 ||
          png[dataStart + 10] !== 0 ||
          png[dataStart + 11] !== 0 ||
          png[dataStart + 12] !== 0
        ) {
          throw new Error("Unsupported PNG dimensions or color format.");
        }
      } else if (type === "trGB") {
        if (metadata || sawIdat || length > 1024 * 1024) {
          throw new Error("Invalid trGB metadata chunk.");
        }
        try {
          metadata = JSON.parse(new TextDecoder().decode(data));
        } catch {
          throw new Error("Invalid trGB metadata JSON.");
        }
      } else if (type === "IDAT") {
        if (endedIdat || !width || !metadata) {
          throw new Error("Unexpected PNG IDAT chunk.");
        }
        sawIdat = true;
        idatChunks.push(data);
      } else if (type === "IEND") {
        if (length !== 0 || !sawIdat) throw new Error("Invalid PNG IEND.");
        sawIend = true;
        break;
      } else {
        const isCritical = (typeBytes[0] & 0x20) === 0;
        if (isCritical) {
          throw new Error(`Unsupported critical PNG chunk: ${type}.`);
        }
        if (sawIdat) endedIdat = true;
      }
      if (sawIdat && type !== "IDAT") endedIdat = true;
      if (offset % (1024 * 1024) < 16) await yieldToBrowser();
    }

    if (!sawIend || offset !== png.length || !metadata || !sawIdat) {
      throw new Error("Incomplete TensorRGBA PNG.");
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
      metadata.size > Math.min(MAX_FILE_BYTES, width * height * 4) ||
      typeof metadata.name !== "string" ||
      !/^[0-9a-f]{64}$/.test(metadata.sha256)
    ) {
      throw new Error("Invalid or unsupported trGB metadata.");
    }
    metadata.order = order;

    return { width, height, metadata, idatChunks };
  }

  async function restore(file, onProgress = () => {}) {
    const { width, height, metadata, idatChunks } = await parseContainer(file);
    const rowBytes = width * 4;
    const expectedInflatedBytes = height * (rowBytes + 1);
    const restored = new Uint8Array(metadata.size);
    const inflater = new DecompressionStream("deflate");
    const writer = inflater.writable.getWriter();
    let consumed = 0;
    let rowNumber = 0;
    let previous = null;
    let carry = new Uint8Array();

    const readerTask = (async () => {
      const reader = inflater.readable.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        consumed += value.length;
        if (consumed > expectedInflatedBytes) {
          throw new Error("PNG expands beyond its declared dimensions.");
        }
        const combined = new Uint8Array(carry.length + value.length);
        combined.set(carry);
        combined.set(value, carry.length);
        let position = 0;
        while (combined.length - position >= rowBytes + 1) {
          if (rowNumber >= height) {
            throw new Error("PNG contains too many image rows.");
          }
          const scanline = combined.subarray(position, position + rowBytes + 1);
          const row = unfilterRow(scanline, previous);
          for (let x = 0; x < width; x++) {
            const pixelIndex =
              metadata.order === "row"
                ? rowNumber * width + x
                : mortonIndex(x, rowNumber);
            const destination = pixelIndex * 4;
            if (destination < metadata.size) {
              const count = Math.min(4, metadata.size - destination);
              restored.set(row.subarray(x * 4, x * 4 + count), destination);
            }
          }
          previous = row;
          rowNumber++;
          position += rowBytes + 1;
          if (rowNumber % 32 === 0) {
            onProgress(rowNumber, height);
            await yieldToBrowser();
          }
        }
        carry = combined.slice(position);
      }
    })();

    try {
      for (const chunk of idatChunks) await writer.write(chunk);
      await writer.close();
      await readerTask;
    } catch (error) {
      await writer.abort(error).catch(() => {});
      throw error;
    }
    if (
      rowNumber !== height ||
      carry.length ||
      consumed !== expectedInflatedBytes
    ) {
      throw new Error("PNG image data has an invalid decompressed length.");
    }
    const hash = await crypto.subtle.digest("SHA-256", restored);
    const digest = Array.from(new Uint8Array(hash), (byte) =>
      byte.toString(16).padStart(2, "0"),
    ).join("");
    if (digest !== metadata.sha256) {
      throw new Error("SHA-256 mismatch. The file was not restored.");
    }
    return { bytes: restored, name: safeFilename(metadata.name), digest };
  }

  window.TensorRGBAContainer = Object.freeze({ restore });
})();
