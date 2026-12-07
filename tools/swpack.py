#!/usr/bin/env python3
"""swpack.py — pack a safetensors model into a Softwell vSSD image.
Build-time host tool. Input: model.safetensors (F32 only in v1).
Output: a .swssd image + a JSON manifest.

Image layout (4 KiB pages):
  page 0: JSON directory (tensor name -> page, bytes, shape, dtype), padded.
  page 1+: raw f32 payloads, one tensor per page-aligned run, in sorted-name order.
The manifest mirrors the directory plus the image SHA-256 and per-tensor SHA-256.

Usage: python3 tools/swpack.py model.safetensors out.swssd [manifest.json]
"""
import hashlib
import json
import struct
import sys

PAGE = 4096


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    src, dst = argv[1], argv[2]
    man_path = argv[3] if len(argv) > 3 else None
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data_start = 8 + n
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        for name, t in tensors.items():
            assert t["dtype"] == "F32", f"{name}: dtype {t['dtype']} not F32 (v1)"
        pages = {}
        page = 1
        blobs = []
        for name in sorted(tensors):
            t = tensors[name]
            start, end = t["data_offsets"]
            size = end - start
            assert size % 4 == 0, f"{name}: size {size} not a multiple of 4"
            pages[name] = {"page": page, "bytes": size, "shape": t["shape"],
                           "dtype": t["dtype"]}
            pages[name]["sha256"] = None  # filled below
            n_pages = (size + PAGE - 1) // PAGE
            f.seek(data_start + start)
            payload = f.read(size)
            assert len(payload) == size
            pages[name]["sha256"] = hashlib.sha256(payload).hexdigest()
            blobs.append((page, payload))
            page += n_pages
        total_pages = page
    # The directory (272 tensors) does not fit in one page: page 0 holds a tiny
    # fixed header, pages 1..dir_pages hold the JSON directory, payloads follow.
    # NOTE: `page` above counts payload pages starting at 1; shift them past the
    # directory pages now that dir_pages is known.
    # Shift payload pages past the directory. The directory JSON is built AFTER
    # the shift (its page numbers change length when shifted), and dir_pages is
    # recomputed to a fixpoint: a page-number growth of a few bytes must not push
    # the directory onto one more page after the shift was applied.
    payload_pages = total_pages - 1  # total_pages here is 1 + payload pages
    dir_pages = 0
    for _ in range(4):
        shifted = {name: dict(v, page=v["page"] + dir_pages)
                   for name, v in pages.items()}
        dir_json = json.dumps({"format": "swssd-1", "tensors": shifted}).encode()
        new_dir_pages = (len(dir_json) + PAGE - 1) // PAGE
        if new_dir_pages == dir_pages:
            pages = shifted
            blobs = [(pg + dir_pages, payload) for pg, payload in blobs]
            break
        dir_pages = new_dir_pages
    else:
        raise AssertionError("dir_pages did not converge")
    total_pages = 1 + dir_pages + payload_pages
    header0 = json.dumps({"format": "swssd-1", "dir_pages": dir_pages,
                          "total_pages": total_pages}).encode()
    assert len(header0) < PAGE
    header0 = header0 + b"\x00" * (PAGE - len(header0))
    dir_bytes = dir_json + b"\x00" * (dir_pages * PAGE - len(dir_json))
    with open(dst, "wb") as f:
        f.write(header0)
        f.write(dir_bytes)
        for pg, payload in blobs:
            assert f.tell() == pg * PAGE, f"page mismatch at {pg}"
            f.write(payload)
            pad = (PAGE - len(payload) % PAGE) % PAGE
            f.write(b"\x00" * pad)
        assert f.tell() == total_pages * PAGE
    image_sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    manifest = {"format": "swssd-1", "dir_pages": dir_pages,
                "total_pages": total_pages, "tensors": pages}
    manifest["image"] = dst
    manifest["image_bytes"] = total_pages * PAGE
    manifest["image_sha256"] = image_sha
    if man_path:
        json.dump(manifest, open(man_path, "w"), indent=1)
    print(f"swpack: {len(tensors)} tensors, {total_pages} pages "
          f"({total_pages * PAGE} bytes), image sha256 {image_sha[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
