import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from packer.packer import (
    FormatError,
    _unfilter,
    morton_index,
    pack_file,
    side_for_size,
    unpack_file,
)


def rewrite_trgb(png, version, omit_order=False):
    offset = 8
    while offset < len(png):
        length = int.from_bytes(png[offset : offset + 4], "big")
        chunk_type = png[offset + 4 : offset + 8]
        end = offset + length + 12
        if chunk_type == b"trGB":
            metadata = json.loads(png[offset + 8 : offset + 8 + length])
            metadata["version"] = version
            if omit_order:
                metadata.pop("order", None)
            payload = json.dumps(metadata, separators=(",", ":")).encode()
            body = chunk_type + payload
            replacement = (
                struct.pack(">I", len(payload))
                + body
                + struct.pack(">I", zlib.crc32(body))
            )
            return png[:offset] + replacement + png[end:]
        offset = end
    raise AssertionError("PNG has no trGB chunk")


def decode_png_rows(png):
    offset = 8
    width = None
    idat = []
    while offset < len(png):
        length = int.from_bytes(png[offset : offset + 4], "big")
        chunk_type = png[offset + 4 : offset + 8]
        payload = png[offset + 8 : offset + 8 + length]
        if chunk_type == b"IHDR":
            width = int.from_bytes(payload[:4], "big")
        elif chunk_type == b"IDAT":
            idat.append(payload)
        offset += length + 12
    return width, zlib.decompress(b"".join(idat))


def filter_score(row, previous, filter_type):
    score = 0
    for index, value in enumerate(row):
        left = row[index - 4] if index >= 4 else 0
        above = previous[index] if previous is not None else 0
        upper_left = (
            previous[index - 4]
            if previous is not None and index >= 4
            else 0
        )
        if filter_type == 1:
            predictor = left
        elif filter_type == 2:
            predictor = above
        elif filter_type == 3:
            predictor = (left + above) // 2
        elif filter_type == 4:
            predictor = packer_paeth(left, above, upper_left)
        else:
            predictor = 0
        residual = (value - predictor) & 0xFF
        score += abs(residual if residual < 128 else residual - 256)
    return score


def packer_paeth(left, above, upper_left):
    estimate = left + above - upper_left
    distances = (
        abs(estimate - left),
        abs(estimate - above),
        abs(estimate - upper_left),
    )
    return (left, above, upper_left)[distances.index(min(distances))]


class MortonPngContainerTests(unittest.TestCase):
    def test_morton_indices_cover_each_coordinate_once(self):
        indexes = {
            morton_index(x, y)
            for y in range(16)
            for x in range(16)
        }
        self.assertEqual(indexes, set(range(16 * 16)))

    def test_side_is_power_of_two_and_respects_dimension_limit(self):
        self.assertEqual(side_for_size(0), 1)
        self.assertEqual(side_for_size(5), 2)
        self.assertEqual(side_for_size(4 * 16_384**2), 16_384)
        with self.assertRaises(ValueError):
            side_for_size(4 * 16_384**2 + 1)

    def test_round_trip_preserves_exact_bytes_and_hash(self):
        fixtures = (
            b"",
            b"\x00",
            b"\x00\xff\x10",
            b"\x00\xff\x10\x80",
            bytes(range(256)) * 300,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, content in enumerate(fixtures):
                with self.subTest(length=len(content)):
                    source = root / f"source-{index}.bin"
                    packed = root / f"packed-{index}.png"
                    restored = root / f"restored-{index}.bin"
                    source.write_bytes(content)

                    pack_file(source, packed)
                    metadata = unpack_file(packed, restored)

                    self.assertEqual(restored.read_bytes(), content)
                    self.assertEqual(
                        metadata["sha256"],
                        hashlib.sha256(content).hexdigest(),
                    )

    def test_round_trip_supports_morton_and_row_layouts(self):
        content = bytes((index * 47 + index // 7) & 0xFF for index in range(5003))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            source.write_bytes(content)
            for order in ("morton", "row"):
                with self.subTest(order=order):
                    packed = root / f"{order}.png"
                    restored = root / f"{order}.bin"
                    pack_file(source, packed, order=order)
                    metadata = unpack_file(packed, restored)
                    self.assertEqual(metadata["version"], 2)
                    self.assertEqual(metadata["order"], order)
                    self.assertEqual(restored.read_bytes(), content)

    def test_png_encoder_chooses_a_minimum_score_filter_for_each_row(self):
        content = bytes((index * 31 + index // 3) & 0xFF for index in range(4097))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            packed = root / "packed.png"
            source.write_bytes(content)
            pack_file(source, packed)
            width, scanlines = decode_png_rows(packed.read_bytes())
            previous = None
            row_bytes = width * 4
            for y in range(width):
                scanline = scanlines[y * (row_bytes + 1) : (y + 1) * (row_bytes + 1)]
                filter_type = scanline[0]
                self.assertIn(filter_type, range(5))
                row = _unfilter(scanline, previous, 4)
                self.assertEqual(
                    filter_score(row, previous, filter_type),
                    min(filter_score(row, previous, candidate) for candidate in range(5)),
                )
                previous = row

    def test_legacy_v1_morton_is_still_supported(self):
        content = b"legacy TensorRGBA v1 bytes" * 17
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            source.write_bytes(content)
            source_png = root / "source.png"
            pack_file(source, source_png)
            for omit_order in (False, True):
                with self.subTest(omit_order=omit_order):
                    packed = root / f"legacy-v1-{omit_order}.png"
                    restored = root / f"restored-{omit_order}.bin"
                    packed.write_bytes(
                        rewrite_trgb(
                            source_png.read_bytes(), 1, omit_order=omit_order
                        )
                    )

                    metadata = unpack_file(packed, restored)

                    self.assertEqual(metadata["version"], 1)
                    self.assertEqual(metadata["order"], "morton")
                    self.assertEqual(restored.read_bytes(), content)

    def test_corrupted_chunk_is_rejected_without_replacing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            packed = root / "packed.png"
            output = root / "restored.bin"
            source.write_bytes(b"model bytes" * 100)
            output.write_bytes(b"existing output")
            pack_file(source, packed)

            png = bytearray(packed.read_bytes())
            offset = 8
            while offset < len(png):
                length = int.from_bytes(png[offset : offset + 4], "big")
                chunk_type = png[offset + 4 : offset + 8]
                if chunk_type == b"IDAT":
                    png[offset + 8 + length] ^= 0x01
                    break
                offset += length + 12
            else:
                self.fail("Packed PNG has no IDAT chunk")
            packed.write_bytes(png)

            with self.assertRaises(FormatError):
                unpack_file(packed, output)
            self.assertEqual(output.read_bytes(), b"existing output")

    def test_hash_mismatch_is_rejected_even_when_metadata_crc_is_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            packed = root / "packed.png"
            output = root / "restored.bin"
            source.write_bytes(b"the data hash must match")
            output.write_bytes(b"keep this output")
            pack_file(source, packed)

            png = bytearray(packed.read_bytes())
            offset = 8
            while offset < len(png):
                length = int.from_bytes(png[offset : offset + 4], "big")
                chunk_type = png[offset + 4 : offset + 8]
                if chunk_type == b"trGB":
                    metadata = json.loads(
                        png[offset + 8 : offset + 8 + length].decode("utf-8")
                    )
                    metadata["sha256"] = "0" * 64
                    payload = json.dumps(
                        metadata, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")
                    body = chunk_type + payload
                    replacement = (
                        struct.pack(">I", len(payload))
                        + body
                        + struct.pack(">I", zlib.crc32(body))
                    )
                    png[offset : offset + length + 12] = replacement
                    break
                offset += length + 12
            else:
                self.fail("Packed PNG has no trGB chunk")
            packed.write_bytes(png)

            with self.assertRaisesRegex(FormatError, "SHA-256 mismatch"):
                unpack_file(packed, output)
            self.assertEqual(output.read_bytes(), b"keep this output")


if __name__ == "__main__":
    unittest.main()
