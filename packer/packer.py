#!/usr/bin/env python3
"""Pack arbitrary files into reversible TensorRGBA PNG containers."""

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FORMAT_VERSION = 2
CHUNK_SIZE = 64 * 1024
MAX_SIDE = 16_384
MAX_METADATA_SIZE = 1024 * 1024

_MORTON_BYTE = tuple(
    sum(((value >> bit) & 1) << (bit * 2) for bit in range(8))
    for value in range(256)
)


class FormatError(ValueError):
    """Raised when an input PNG is not a valid TensorRGBA container."""


def morton_index(x, y):
    """Return the Z-order index for a coordinate pair below 16384."""
    return (
        _MORTON_BYTE[x & 0xFF]
        | (_MORTON_BYTE[y & 0xFF] << 1)
        | (_MORTON_BYTE[(x >> 8) & 0x3F] << 16)
        | (_MORTON_BYTE[(y >> 8) & 0x3F] << 17)
    )


def side_for_size(size):
    pixel_count = max(1, (size + 3) // 4)
    side = 1
    while side * side < pixel_count:
        side <<= 1
    if side > MAX_SIDE:
        raise ValueError(f"File is too large for PNG dimensions (side > {MAX_SIDE})")
    return side


def _chunk(chunk_type, data):
    body = chunk_type + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def _write_idat(output, compressor, data):
    compressed = compressor.compress(data)
    for offset in range(0, len(compressed), CHUNK_SIZE):
        output.write(_chunk(b"IDAT", compressed[offset : offset + CHUNK_SIZE]))


def _filter_row(row, previous, bytes_per_pixel=4):
    best_score = None
    best_row = None
    for filter_type in range(5):
        filtered = bytearray(len(row) + 1)
        filtered[0] = filter_type
        score = 0
        for index, value in enumerate(row):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            above = previous[index] if previous is not None else 0
            upper_left = (
                previous[index - bytes_per_pixel]
                if previous is not None and index >= bytes_per_pixel
                else 0
            )
            if filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                predictor = _paeth(left, above, upper_left)
            else:
                predictor = 0
            residual = (value - predictor) & 0xFF
            filtered[index + 1] = residual
            score += abs(residual if residual < 128 else residual - 256)
        if best_score is None or score < best_score:
            best_score = score
            best_row = filtered
    return best_row


def pack_file(input_path, output_path, order="morton"):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if order not in ("morton", "row"):
        raise ValueError("Order must be 'morton' or 'row'")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    size = input_path.stat().st_size
    side = side_for_size(size)
    digest = hashlib.sha256()
    with input_path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(block)
    metadata = json.dumps(
        {
            "version": FORMAT_VERSION,
            "name": input_path.name,
            "size": size,
            "side": side,
            "sha256": digest.hexdigest(),
            "order": order,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(metadata) > MAX_METADATA_SIZE:
        raise ValueError("Metadata is too large")

    source_sha256 = digest.hexdigest()
    ihdr = struct.pack(">IIBBBBB", side, side, 8, 6, 0, 0, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("rb") as source:
        mapped = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) if size else None
        try:
            with output_path.open("wb") as output:
                output.write(PNG_SIGNATURE)
                output.write(_chunk(b"IHDR", ihdr))
                output.write(_chunk(b"trGB", metadata))
                compressor = zlib.compressobj()
                previous = None
                for y in range(side):
                    row = bytearray(side * 4)
                    for x in range(side):
                        pixel_index = (
                            y * side + x
                            if order == "row"
                            else morton_index(x, y)
                        )
                        source_offset = pixel_index * 4
                        if source_offset < size:
                            count = min(4, size - source_offset)
                            row[x * 4 : x * 4 + count] = mapped[
                                source_offset : source_offset + count
                            ]

                    filtered = _filter_row(row, previous)
                    _write_idat(output, compressor, filtered)
                    previous = row
                compressed = compressor.flush()
                for offset in range(0, len(compressed), CHUNK_SIZE):
                    output.write(_chunk(b"IDAT", compressed[offset : offset + CHUNK_SIZE]))
                output.write(_chunk(b"IEND", b""))
        finally:
            if mapped is not None:
                mapped.close()
    return source_sha256


def _paeth(left, above, upper_left):
    estimate = left + above - upper_left
    distances = (
        abs(estimate - left),
        abs(estimate - above),
        abs(estimate - upper_left),
    )
    return (left, above, upper_left)[distances.index(min(distances))]


def _unfilter(scanline, previous, bytes_per_pixel):
    filter_type = scanline[0]
    row = bytearray(scanline[1:])
    for index in range(len(row)):
        left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
        above = previous[index] if previous is not None else 0
        upper_left = (
            previous[index - bytes_per_pixel]
            if previous is not None and index >= bytes_per_pixel
            else 0
        )
        if filter_type == 1:
            row[index] = (row[index] + left) & 0xFF
        elif filter_type == 2:
            row[index] = (row[index] + above) & 0xFF
        elif filter_type == 3:
            row[index] = (row[index] + ((left + above) // 2)) & 0xFF
        elif filter_type == 4:
            row[index] = (row[index] + _paeth(left, above, upper_left)) & 0xFF
        elif filter_type != 0:
            raise FormatError(f"Unsupported PNG filter {filter_type}")
    return row


def _read_exact(source, count):
    data = source.read(count)
    if len(data) != count:
        raise FormatError("Truncated PNG")
    return data


def unpack_file(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    output_file = None
    restored = None

    try:
        with input_path.open("rb") as source:
            if _read_exact(source, len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                raise FormatError("Invalid PNG signature")

            width = height = None
            metadata = None
            inflater = zlib.decompressobj()
            row_bytes = None
            pending = bytearray()
            previous = None
            row_number = 0
            seen_idat = False
            ended_idat = False
            seen_iend = False

            def consume_decompressed(data):
                nonlocal previous, row_number
                pending.extend(data)
                while row_bytes is not None and len(pending) >= row_bytes + 1:
                    scanline = pending[: row_bytes + 1]
                    del pending[: row_bytes + 1]
                    row = _unfilter(scanline, previous, 4)
                    for x in range(width):
                        pixel_index = (
                            row_number * width + x
                            if metadata["order"] == "row"
                            else morton_index(x, row_number)
                        )
                        destination = pixel_index * 4
                        if destination < metadata["size"]:
                            count = min(4, metadata["size"] - destination)
                            restored[destination : destination + count] = row[
                                x * 4 : x * 4 + count
                            ]
                    previous = row
                    row_number += 1
                    if row_number > height:
                        raise FormatError("PNG decompressed data is too long")

            while not seen_iend:
                chunk_header = source.read(8)
                if not chunk_header:
                    raise FormatError("PNG is missing IEND")
                if len(chunk_header) != 8:
                    raise FormatError("Truncated PNG chunk header")
                chunk_length, chunk_type = struct.unpack(">I4s", chunk_header)
                if width is None and chunk_type != b"IHDR":
                    raise FormatError("PNG must start with IHDR")
                if chunk_length > MAX_METADATA_SIZE and chunk_type == b"trGB":
                    raise FormatError("Metadata is too large")

                checksum = zlib.crc32(chunk_type)
                payload = bytearray() if chunk_type in (b"IHDR", b"trGB") else None

                if chunk_type == b"IHDR":
                    if width is not None or chunk_length != 13:
                        raise FormatError("Invalid IHDR chunk")
                elif chunk_type == b"trGB":
                    if metadata is not None or seen_idat:
                        raise FormatError("Invalid trGB chunk placement")
                elif chunk_type == b"IDAT":
                    if ended_idat:
                        raise FormatError("PNG IDAT chunks must be consecutive")
                    if width is None or metadata is None:
                        raise FormatError("PNG is missing IHDR or trGB")
                    seen_idat = True
                elif chunk_type not in (b"IHDR", b"trGB", b"IEND", b"PLTE"):
                    if not chunk_type[0] & 0x20:
                        raise FormatError(
                            f"Unsupported critical PNG chunk {chunk_type.decode('ascii', 'replace')}"
                        )
                if seen_idat and chunk_type != b"IDAT":
                    ended_idat = True

                remaining = chunk_length
                while remaining:
                    block = _read_exact(source, min(CHUNK_SIZE, remaining))
                    remaining -= len(block)
                    checksum = zlib.crc32(block, checksum)
                    if payload is not None:
                        payload.extend(block)
                    if chunk_type == b"IDAT":
                        data = block
                        while True:
                            try:
                                decoded = inflater.decompress(data, CHUNK_SIZE)
                            except zlib.error as error:
                                raise FormatError("Invalid compressed PNG stream") from error
                            data = inflater.unconsumed_tail
                            consume_decompressed(decoded)
                            if data:
                                continue
                            if len(decoded) == CHUNK_SIZE:
                                data = b""
                                continue
                            break

                expected_crc = struct.unpack(">I", _read_exact(source, 4))[0]
                if checksum & 0xFFFFFFFF != expected_crc:
                    raise FormatError(f"CRC mismatch in {chunk_type.decode('ascii', 'replace')}")

                if chunk_type == b"IHDR":
                    width, height, depth, color, compression, filtering, interlace = (
                        struct.unpack(">IIBBBBB", payload)
                    )
                    if (
                        width == 0
                        or width != height
                        or width > MAX_SIDE
                        or width & (width - 1)
                        or depth != 8
                        or color != 6
                        or compression != 0
                        or filtering != 0
                        or interlace != 0
                    ):
                        raise FormatError("Unsupported PNG dimensions or color format")
                    row_bytes = width * 4
                elif chunk_type == b"trGB":
                    try:
                        metadata = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise FormatError("Invalid trGB metadata") from error
                    version = metadata.get("version") if isinstance(metadata, dict) else None
                    order = (
                        metadata.get("order", "morton")
                        if version == 1 and isinstance(metadata, dict)
                        else metadata.get("order") if isinstance(metadata, dict) else None
                    )
                    if (
                        not isinstance(metadata, dict)
                        or not isinstance(metadata.get("version"), int)
                        or isinstance(metadata.get("version"), bool)
                        or version not in (1, FORMAT_VERSION)
                        or order not in ("morton", "row")
                        or (version == 1 and order != "morton")
                        or width is None
                        or not isinstance(metadata.get("side"), int)
                        or isinstance(metadata.get("side"), bool)
                        or metadata.get("side") != width
                        or not isinstance(metadata.get("name"), str)
                        or not isinstance(metadata.get("size"), int)
                        or isinstance(metadata.get("size"), bool)
                        or metadata["size"] < 0
                        or metadata["size"] > width * height * 4
                        or not isinstance(metadata.get("sha256"), str)
                        or len(metadata["sha256"]) != 64
                        or any(char not in "0123456789abcdef" for char in metadata["sha256"])
                    ):
                        raise FormatError("Invalid TensorRGBA metadata fields")
                    metadata["order"] = order
                    output_file = tempfile.NamedTemporaryFile(
                        mode="w+b", dir=output_path.parent, delete=False
                    )
                    temp_name = output_file.name
                    output_file.truncate(metadata["size"])
                    restored = mmap.mmap(
                        output_file.fileno(), metadata["size"], access=mmap.ACCESS_WRITE
                    ) if metadata["size"] else bytearray()
                elif chunk_type == b"IEND":
                    if chunk_length != 0 or not seen_idat:
                        raise FormatError("Invalid IEND chunk")
                    seen_iend = True

            if source.read(1):
                raise FormatError("Unexpected data after IEND")
            try:
                consume_decompressed(inflater.flush())
            except zlib.error as error:
                raise FormatError("Invalid compressed PNG stream") from error
            if row_number != height or pending:
                raise FormatError("PNG decompressed data has an invalid length")
            if not inflater.eof or inflater.unused_data:
                raise FormatError("Invalid compressed PNG stream")
            digest = hashlib.sha256(restored).hexdigest()
            if digest != metadata["sha256"]:
                raise FormatError("SHA-256 mismatch; refusing to write output")

            if isinstance(restored, mmap.mmap):
                restored.flush()
                restored.close()
                restored = None
            output_file.close()
            output_file = None
            os.replace(temp_name, output_path)
            temp_name = None
            return metadata
    finally:
        if isinstance(restored, mmap.mmap):
            restored.close()
        if output_file is not None:
            output_file.close()
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pack_parser = subparsers.add_parser("pack", help="pack any file into a PNG")
    pack_parser.add_argument("input", type=Path)
    pack_parser.add_argument("output", type=Path)
    pack_parser.add_argument(
        "--order",
        choices=("morton", "row"),
        default="morton",
        help="pixel byte layout (default: morton)",
    )
    unpack_parser = subparsers.add_parser("unpack", help="restore a file from a PNG")
    unpack_parser.add_argument("input", type=Path)
    unpack_parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "pack":
            source_sha256 = pack_file(args.input, args.output, args.order)
            print(f"Packed {args.input} -> {args.output}")
            print(f"Source SHA-256: {source_sha256}")
        else:
            metadata = unpack_file(args.input, args.output)
            print(
                f"Restored {metadata['name']} -> {args.output} "
                f"(SHA-256 verified: {metadata['sha256']})"
            )
    except (OSError, ValueError, zlib.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
