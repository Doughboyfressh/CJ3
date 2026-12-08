#!/usr/bin/env python3
"""Write a tiny Q4_K GGUF. Four identical rows of 256 weights.

Each weight is the nibble itself: d = 1, dmin = 0, scales = 1, mins = 0,
low nibbles 1, high nibbles 2. Pi's reader reports each weight times 2^24,
so a row summed against ones is 384 * 2^24 = 6442450944.
The file is the checkpoint. Nothing here expands it.
"""
import struct
import sys


def u32(x):
    return struct.pack("<I", x)


def u64(x):
    return struct.pack("<Q", x)


def gguf_str(text):
    raw = text.encode("utf-8")
    return u64(len(raw)) + raw


def q4_block():
    block = bytearray(144)
    # f16 1.0, little endian, then f16 0.
    block[0] = 0x00
    block[1] = 0x3C
    block[4] = 1
    block[5] = 1
    block[6] = 1
    block[7] = 1
    block[12] = 1
    block[13] = 1
    block[14] = 1
    block[15] = 1
    for i in range(128):
        block[16 + i] = 0x21
    return bytes(block)


def main(argv):
    if len(argv) != 2:
        print("usage: write_qwen_row.py OUT.gguf", file=sys.stderr)
        return 2
    parts = [
        b"GGUF",
        u32(3),
        u64(1),
        u64(2),
        gguf_str("general.architecture"),
        u32(8),
        gguf_str("qwen2"),
        gguf_str("general.alignment"),
        u32(4),
        u32(32),
        gguf_str("blk.0.attn_q.weight"),
        u32(2),
        u64(256),
        u64(4),
        u32(12),
        u64(0),
    ]
    header = b"".join(parts)
    data_off = (len(header) + 31) // 32 * 32
    blob = header + bytes(data_off - len(header)) + q4_block() * 4
    open(argv[1], "wb").write(blob)
    print(f"wrote {argv[1]} ({len(blob)} bytes, data at {data_off})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
