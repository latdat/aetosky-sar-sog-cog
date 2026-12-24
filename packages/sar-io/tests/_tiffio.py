"""Small streaming tiled TIFF writer for synthetic tests and sparse local SLCs."""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np


def write_tiled_tiff(path, idx, tiles, bigtiff=True, byte_order=None):
    """Write tiles yielded as (flat tile index, bytes or ndarray).

    All unspecified tiles have offset/count zero. Full padded tiles are required,
    including at image edges. The source can be an iterator, so it need not fit RAM.
    The index supplies W,H,tw,th,spp,dtype,band_names. Existing files are refused.
    """
    bo = byte_order or idx.get("byte_order", "<")
    if bo not in ("<", ">"):
        raise ValueError("Invalid byte order")
    dt = np.dtype(idx["dtype"]).newbyteorder(bo)
    sample_format = {"u": 1, "i": 2, "f": 3}[dt.kind]
    W, H, tw, th, spp = (int(idx[k]) for k in ("W", "H", "tw", "th", "spp"))
    if min(W, H, tw, th, spp) <= 0:
        raise ValueError("Invalid TIFF dimensions")
    nx, ny = (W + tw - 1) // tw, (H + th - 1) // th
    ntiles = nx * ny
    offsets, counts = [0] * ntiles, [0] * ntiles
    metadata = ET.Element("GDALMetadata")
    for i, name in enumerate(idx.get("band_names", ["AMPLITUDE", "PHASE"])):
        ET.SubElement(metadata, "Item", name="NAME", sample=str(i)).text = name
    xml = ET.tostring(metadata, encoding="utf-8") + b"\0"
    long_type, long_fmt = (16, "Q") if bigtiff else (4, "I")
    tags = [(256, 4, [W]), (257, 4, [H]), (258, 3, [dt.itemsize * 8] * spp), (259, 3, [1]),
            (262, 3, [1]), (277, 3, [spp]), (284, 3, [1]), (322, 4, [tw]), (323, 4, [th]),
            (324, long_type, offsets), (325, long_type, counts), (339, 3, [sample_format] * spp),
            (42112, 2, xml)]
    header_size, ns, es, vs = (16, 8, 20, 8) if bigtiff else (8, 2, 12, 4)
    formats = {2: "c", 3: "H", 4: "I", 16: "Q"}
    cursor = header_size + ns + len(tags) * es + vs
    locations = {}
    for tag, typ, vals in tags:
        length = len(vals) * struct.calcsize(formats[typ])
        if length > vs:
            locations[tag] = cursor
            cursor += length
    data_start = (cursor + 7) // 8 * 8
    with Path(path).open("xb") as stream:
        stream.seek(data_start)
        iterator = tiles.items() if hasattr(tiles, "items") else tiles
        for k, tile in iterator:
            k = int(k)
            if not 0 <= k < ntiles or counts[k]:
                raise ValueError(f"Invalid or duplicate tile index {k}")
            raw = tile if isinstance(tile, bytes) else np.asarray(tile, dtype=dt).tobytes()
            if len(raw) != th * tw * spp * dt.itemsize:
                raise ValueError(f"Wrong byte count for tile {k}")
            offsets[k], counts[k] = stream.tell(), len(raw)
            stream.write(raw)
        # Ensure even a completely empty sparse TIFF has its metadata allocation.
        if stream.tell() == data_start:
            stream.write(b"\0")
        stream.seek(0)
        stream.write(b"II" if bo == "<" else b"MM")
        if bigtiff:
            stream.write(struct.pack(bo + "HHHQ", 43, 8, 0, header_size))
        else:
            stream.write(struct.pack(bo + "HI", 42, header_size))
        stream.write(struct.pack(bo + ("Q" if bigtiff else "H"), len(tags)))
        for tag, typ, vals in tags:
            raw = vals if typ == 2 else struct.pack(bo + formats[typ] * len(vals), *vals)
            stream.write(struct.pack(bo + ("HHQ" if bigtiff else "HHI"), tag, typ, len(vals)))
            stream.write(struct.pack(bo + long_fmt, locations[tag]) if tag in locations else raw.ljust(vs, b"\0"))
        stream.write(b"\0" * vs)
        for tag, typ, vals in tags:
            if tag in locations:
                stream.seek(locations[tag])
                stream.write(vals if typ == 2 else struct.pack(bo + formats[typ] * len(vals), *vals))
    return Path(path)
