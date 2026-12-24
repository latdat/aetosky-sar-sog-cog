"""Local, uncompressed chunky TIFF/BigTIFF SLC reader; no network access."""
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

_TYPES = {1: "B", 2: "c", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i",
          11: "f", 12: "d", 16: "Q", 17: "q", 18: "Q"}
_DTYPES = {(16, 1): "u2", (16, 2): "i2", (32, 1): "u4", (32, 2): "i4", (32, 3): "f4"}
def open_local_slc(tif_path):
    """Parse the first image directory (IFD0), including out-of-IFD arrays, in either TIFF byte order."""
    path = Path(tif_path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        def get(offset, length):
            if offset < 0 or length < 0 or offset + length > size:
                raise ValueError("TIFF offset/count exceeds file size")
            stream.seek(offset)
            data = stream.read(length)
            if len(data) != length:
                raise IOError("Truncated TIFF")
            return data

        signature = get(0, 4)
        if signature[:2] not in (b"II", b"MM"):
            raise ValueError("Invalid TIFF byte order")
        bo = "<" if signature[:2] == b"II" else ">"
        magic = struct.unpack(bo + "H", signature[2:])[0]
        if magic not in (42, 43):
            raise ValueError("Invalid TIFF magic")
        big = magic == 43
        if big and struct.unpack(bo + "HH", get(4, 4)) != (8, 0):
            raise ValueError("Unsupported BigTIFF offset size")
        offset = struct.unpack(bo + ("Q" if big else "I"), get(8 if big else 4, 8 if big else 4))[0]
        ns, es, vs = (8, 20, 8) if big else (2, 12, 4)
        n = struct.unpack(bo + ("Q" if big else "H"), get(offset, ns))[0]
        entries = get(offset + ns, n * es)
        tags = {}
        wanted = {256, 257, 258, 259, 262, 277, 284, 322, 323, 324, 325, 339, 42112}
        for i in range(n):
            entry = entries[i * es:(i + 1) * es]
            tag, typ = struct.unpack(bo + "HH", entry[:4])
            if tag not in wanted:
                continue
            if typ not in _TYPES:
                raise ValueError(f"Unsupported TIFF type {typ} for tag {tag}")
            count = struct.unpack(bo + ("Q" if big else "I"), entry[4:12] if big else entry[4:8])[0]
            fmt = _TYPES[typ]
            length = count * struct.calcsize(fmt)
            raw = entry[-vs:]
            if length > vs:
                raw = get(struct.unpack(bo + ("Q" if big else "I"), raw)[0], length)
            tags[tag] = (raw[:length].rstrip(b"\0").decode("utf-8") if typ == 2
                         else list(struct.unpack(bo + fmt * count, raw[:length])))

    def scalar(tag, default=None):
        values = tags.get(tag, [default])
        return values[0]

    if scalar(259, 1) != 1:
        raise ValueError("Only uncompressed TIFF is supported (Compression=1)")
    if scalar(284, 1) != 1:
        raise ValueError("Only chunky TIFF is supported (PlanarConfiguration=1)")
    for tag in (256, 257, 258, 322, 323, 324, 325):
        if tag not in tags:
            raise ValueError(f"Missing TIFF tag {tag}")
    bits, sfmt = scalar(258), scalar(339, 1)
    if any(v != bits for v in tags[258]) or any(v != sfmt for v in tags.get(339, [sfmt])):
        raise ValueError("Mixed sample types are unsupported")
    if (bits, sfmt) not in _DTYPES:
        raise ValueError(f"Unsupported TIFF sample bits={bits}, format={sfmt}")
    idx = dict(path=str(path.resolve()), W=scalar(256), H=scalar(257), tw=scalar(322), th=scalar(323),
               spp=scalar(277, 1), planar=1, bits=bits, sample_format=sfmt, dtype=bo + _DTYPES[bits, sfmt],
               byte_order=bo, tile_offsets=tags[324], tile_byte_counts=tags[325], band_names=[])
    if min(idx[k] for k in ("W", "H", "tw", "th")) <= 0 or idx["spp"] < 2:
        raise ValueError("Invalid TIFF dimensions or fewer than two SLC bands")
    ntiles = math.ceil(idx["W"] / idx["tw"]) * math.ceil(idx["H"] / idx["th"])
    if len(tags[324]) != ntiles or len(tags[325]) != ntiles:
        raise ValueError("TIFF tile table length does not match dimensions")
    expected = idx["tw"] * idx["th"] * idx["spp"] * np.dtype(idx["dtype"]).itemsize
    for off, count in zip(tags[324], tags[325]):
        if count and (count != expected or off <= 0 or off + count > size):
            raise ValueError("Invalid uncompressed TIFF tile offset/byte count")
    if tags.get(42112):
        metadata = ET.fromstring(tags[42112])
        names = {int(item.get("sample", "0")): item.text for item in metadata.findall("Item")
                 if item.get("name") == "NAME"}
        idx["band_names"] = [names.get(i, "") for i in range(idx["spp"])]
    return idx


def tile_available(idx):
    """Return the raw tile-grid data mask."""
    return (np.asarray(idx["tile_byte_counts"]) > 0).reshape(
        math.ceil(idx["H"] / idx["th"]), math.ceil(idx["W"] / idx["tw"]))


def _read_bands(idx, r0, r1, c0, c1):
    r0, r1 = max(0, int(r0)), min(idx["H"], int(r1))
    c0, c1 = max(0, int(c0)), min(idx["W"], int(c1))
    if r1 <= r0 or c1 <= c0:
        raise ValueError("Empty TIFF window")
    out = np.full((r1 - r0, c1 - c0, idx["spp"]), np.nan, dtype=np.float32)
    th, tw = idx["th"], idx["tw"]
    nx = math.ceil(idx["W"] / tw)
    with open(idx["path"], "rb") as stream:
        for ty in range(r0 // th, (r1 - 1) // th + 1):
            for tx in range(c0 // tw, (c1 - 1) // tw + 1):
                k = ty * nx + tx
                count = idx["tile_byte_counts"][k]
                if not count:
                    continue
                stream.seek(idx["tile_offsets"][k])
                raw = stream.read(count)
                if len(raw) != count:
                    raise IOError(f"Truncated TIFF tile ({ty}, {tx})")
                tile = np.frombuffer(raw, dtype=idx["dtype"]).reshape(th, tw, idx["spp"])
                ys, ye = max(r0, ty * th), min(r1, (ty + 1) * th)
                xs, xe = max(c0, tx * tw), min(c1, (tx + 1) * tw)
                out[ys-r0:ye-r0, xs-c0:xe-c0] = tile[ys-ty*th:ye-ty*th, xs-tx*tw:xe-tx*tw]
    return out


def read_window(idx, r0, r1, c0, c1):
    """Return (complex64 window, bool nodata mask). Missing tiles are NaN; 16-bit phase 0..65535 means 0..2*pi."""
    out = _read_bands(idx, r0, r1, c0, c1)
    if idx["band_names"][:2] == ["AMPLITUDE", "PHASE"]:
        if idx["bits"] == 16 and idx["sample_format"] == 1:
            phase = (out[..., 1] / 65535.0) * (2.0 * math.pi)
            chip = (out[..., 0] * np.exp(1j * phase)).astype(np.complex64)
        else:
            chip = (out[..., 0] * np.exp(1j * out[..., 1])).astype(np.complex64)
    else:
        chip = (out[..., 0] + 1j * out[..., 1]).astype(np.complex64)
    return chip, ~np.isfinite(chip)


def read_amplitude_block(idx, r0, r1, c0, c1):
    """Stored amplitude as float64, without a complex64 power conversion."""
    bands = _read_bands(idx, r0, r1, c0, c1).astype(np.float64)
    if idx["band_names"][:2] == ["AMPLITUDE", "PHASE"]:
        return bands[..., 0]
    return np.hypot(bands[..., 0], bands[..., 1])
