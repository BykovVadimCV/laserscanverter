from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from laserscanverter.ingest.e57_binary import (
    BLOB_HEADER_BYTES,
    BLOB_SECTION_ID,
    COMPRESSED_VECTOR_HEADER_BYTES,
    COMPRESSED_VECTOR_SECTION_ID,
    HEADER_SIZE_BYTES,
    PACKET_DATA,
    PACKET_IGNORED,
    PACKET_INDEX,
    crc32c,
)

PAGE_SIZE = 1024
PAYLOAD_SIZE = PAGE_SIZE - 4


@dataclass(frozen=True)
class SyntheticField:
    name: str
    kind: str
    values: np.ndarray
    double: bool = False
    minimum: int = 0
    maximum: int = 0
    scale: float = 1.0
    offset: float = 0.0
    xml_tag: str | None = None
    float_min: float | None = None
    float_max: float | None = None


@dataclass(frozen=True)
class SyntheticScan:
    fields: tuple[SyntheticField, ...]
    guid: str | None = "{scan-0}"
    name: str | None = "Scan 0"
    description: str | None = None
    sensor_vendor: str | None = None
    sensor_model: str | None = None
    sensor_software: str | None = None
    rotation: tuple[float, float, float, float] | None = (1.0, 0.0, 0.0, 0.0)
    translation: tuple[float, float, float] | None = (0.0, 0.0, 0.0)
    omit_pose: bool = False
    index_bounds: dict[str, int] | None = None
    spherical_bounds: dict[str, float] | None = None
    cartesian_bounds: dict[str, float] | None = None
    intensity_limits: tuple[float, float] | None = None
    color_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    max_records_per_packet: int = 250
    include_closing_packet: bool = False
    include_aux_packets: bool = False


@dataclass(frozen=True)
class SyntheticImage:
    representation: str
    image_format: str
    payload: bytes
    width: int
    height: int
    guid: str = "{img-0}"
    name: str = "Image 0"
    associated_data3d_guid: str | None = "{scan-0}"
    rotation: tuple[float, float, float, float] | None = (1.0, 0.0, 0.0, 0.0)
    translation: tuple[float, float, float] | None = (0.0, 0.0, 0.0)
    omit_pose: bool = False
    intrinsics: dict[str, float] | None = None
    mask_payload: bytes | None = None
    sensor_vendor: str | None = None
    sensor_model: str | None = None


def _pack_field_bytestream(field: SyntheticField) -> bytes:
    if field.kind == "Float":
        dtype = "<f8" if field.double else "<f4"
        return np.asarray(field.values, dtype=dtype).tobytes()
    bits = (field.maximum - field.minimum).bit_length() if field.maximum > field.minimum else 0
    if bits == 0:
        return b""
    if field.kind == "ScaledInteger":
        ints = np.rint((np.asarray(field.values, dtype=np.float64) - field.offset) / field.scale)
        q_vals = ints.astype(np.int64)
    else:
        q_vals = np.asarray(field.values, dtype=np.int64)
    unsigned = [int(v) - field.minimum for v in q_vals]
    out = bytearray()
    accum = 0
    acc_bits = 0
    for u in unsigned:
        accum |= u << acc_bits
        acc_bits += bits
        while acc_bits >= 8:
            out.append(accum & 0xFF)
            accum >>= 8
            acc_bits -= 8
    if acc_bits > 0:
        out.append(accum & 0xFF)
    return bytes(out)


def _logical_to_physical(logical_offset: int) -> int:
    page_idx, in_page = divmod(logical_offset, PAYLOAD_SIZE)
    return page_idx * PAGE_SIZE + in_page


def _build_scan_packets(scan: SyntheticScan) -> tuple[bytes, int]:
    n_records = len(scan.fields[0].values)
    streams = [_pack_field_bytestream(field) for field in scan.fields]
    n_streams = len(streams)
    packet_bytes = bytearray()

    if scan.include_aux_packets:
        packet_bytes.extend(struct.pack("<BBH", PACKET_INDEX, 0, 7) + b"\x00" * 4)
        packet_bytes.extend(struct.pack("<BBH", PACKET_IGNORED, 0, 11) + b"\xab" * 8)

    # Split field streams proportionally so individual bit-packed records straddle DataPackets.
    total_lens = [len(s) for s in streams]
    n_packets = max(1, (n_records + scan.max_records_per_packet - 1) // scan.max_records_per_packet)
    cursors = [0] * n_streams
    for pkt_idx in range(n_packets):
        if pkt_idx == n_packets - 1:
            slices = [s[c:] for s, c in zip(streams, cursors, strict=True)]
        else:
            frac = (pkt_idx + 1) / n_packets
            slices = []
            for idx, (s, c, total_l) in enumerate(zip(streams, cursors, total_lens, strict=True)):
                end = int(round(total_l * frac))
                if idx == 0 and end == c and c < total_l:
                    end += 1
                slices.append(s[c:end])
                cursors[idx] = end
        blens = [len(sl) for sl in slices]
        plen = 6 + 2 * n_streams + sum(blens)
        packet_bytes.extend(struct.pack("<BBHH", PACKET_DATA, 0, plen - 1, n_streams))
        packet_bytes.extend(struct.pack(f"<{n_streams}H", *blens))
        for sl in slices:
            packet_bytes.extend(sl)

    if scan.include_closing_packet:
        packet_bytes.extend(struct.pack("<BBHH", PACKET_DATA, 0, 7, 0) + b"\x00\x00")

    return bytes(packet_bytes), n_records


def _pose_xml(
    rot: tuple[float, float, float, float] | None,
    tr: tuple[float, float, float] | None,
) -> str:
    parts = ['<pose type="Structure">']
    if rot is not None:
        parts.append(
            '<rotation type="Structure">'
            f'<w type="Float">{rot[0]}</w>'
            f'<x type="Float">{rot[1]}</x>'
            f'<y type="Float">{rot[2]}</y>'
            f'<z type="Float">{rot[3]}</z>'
            "</rotation>"
        )
    if tr is not None:
        parts.append(
            '<translation type="Structure">'
            f'<x type="Float">{tr[0]}</x>'
            f'<y type="Float">{tr[1]}</y>'
            f'<z type="Float">{tr[2]}</z>'
            "</translation>"
        )
    parts.append("</pose>")
    return "".join(parts)


def write_synthetic_e57(
    path: Path,
    scans: list[SyntheticScan],
    images: list[SyntheticImage] | None = None,
    *,
    extensions: dict[str, str] | None = None,
    coordinate_metadata: str | None = None,
    raw_xml_override: bytes | None = None,
) -> Path:
    logical = bytearray(b"\x00" * HEADER_SIZE_BYTES)
    scan_offsets: list[tuple[int, int]] = []
    for scan in scans:
        sec_logical = len(logical)
        sec_phys = _logical_to_physical(sec_logical)
        packets_bytes, n_records = _build_scan_packets(scan)
        data_phys = _logical_to_physical(sec_logical + COMPRESSED_VECTOR_HEADER_BYTES)
        sec_len = COMPRESSED_VECTOR_HEADER_BYTES + len(packets_bytes)
        logical.extend(
            struct.pack(
                "<B7sQQQ",
                COMPRESSED_VECTOR_SECTION_ID,
                b"\x00" * 7,
                sec_len,
                data_phys,
                0,
            )
        )
        logical.extend(packets_bytes)
        scan_offsets.append((sec_phys, n_records))

    image_entries = images or []
    image_offsets: list[tuple[int, int | None]] = []
    for img in image_entries:
        blob_logical = len(logical)
        blob_phys = _logical_to_physical(blob_logical)
        logical.extend(
            struct.pack(
                "<B7sQ",
                BLOB_SECTION_ID,
                b"\x00" * 7,
                BLOB_HEADER_BYTES + len(img.payload),
            )
        )
        logical.extend(img.payload)
        mask_phys: int | None = None
        if img.mask_payload is not None:
            mask_logical = len(logical)
            mask_phys = _logical_to_physical(mask_logical)
            logical.extend(
                struct.pack(
                    "<B7sQ",
                    BLOB_SECTION_ID,
                    b"\x00" * 7,
                    BLOB_HEADER_BYTES + len(img.mask_payload),
                )
            )
            logical.extend(img.mask_payload)
        image_offsets.append((blob_phys, mask_phys))

    ns_attrs = 'xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0"'
    if extensions:
        ns_attrs += "".join(f' xmlns:{p}="{escape(u)}"' for p, u in extensions.items())
    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<e57Root type="Structure" {ns_attrs}>',
        '<formatName type="String">ASTM E57 3D Imaging Data File</formatName>',
        '<guid type="String">{root-guid}</guid>',
        '<versionMajor type="Integer">1</versionMajor>',
        '<versionMinor type="Integer"/>',
    ]
    if coordinate_metadata:
        xml_parts.append(
            f'<coordinateMetadata type="String">{escape(coordinate_metadata)}</coordinateMetadata>'
        )
    xml_parts.append('<data3D type="Vector" allowHeterogeneousChildren="1">')
    for scan, (sec_phys, n_records) in zip(scans, scan_offsets, strict=True):
        xml_parts.append('<vectorChild type="Structure">')
        if scan.guid is not None:
            xml_parts.append(f'<guid type="String">{escape(scan.guid)}</guid>')
        if scan.name is not None:
            xml_parts.append(f'<name type="String">{escape(scan.name)}</name>')
        if scan.description is not None:
            xml_parts.append(f'<description type="String">{escape(scan.description)}</description>')
        if scan.sensor_vendor is not None:
            xml_parts.append(
                f'<sensorVendor type="String">{escape(scan.sensor_vendor)}</sensorVendor>'
            )
        if scan.sensor_model is not None:
            xml_parts.append(
                f'<sensorModel type="String">{escape(scan.sensor_model)}</sensorModel>'
            )
        if scan.sensor_software is not None:
            xml_parts.append(
                f'<sensorSoftwareVersion type="String">'
                f"{escape(scan.sensor_software)}</sensorSoftwareVersion>"
            )
        if not scan.omit_pose:
            xml_parts.append(_pose_xml(scan.rotation, scan.translation))
        if scan.index_bounds:
            ib = "".join(f'<{k} type="Integer">{v}</{k}>' for k, v in scan.index_bounds.items())
            xml_parts.append(f'<indexBounds type="Structure">{ib}</indexBounds>')
        if scan.spherical_bounds:
            sb = "".join(f'<{k} type="Float">{v}</{k}>' for k, v in scan.spherical_bounds.items())
            xml_parts.append(f'<sphericalBounds type="Structure">{sb}</sphericalBounds>')
        if scan.cartesian_bounds:
            cb = "".join(f'<{k} type="Float">{v}</{k}>' for k, v in scan.cartesian_bounds.items())
            xml_parts.append(f'<cartesianBounds type="Structure">{cb}</cartesianBounds>')
        if scan.intensity_limits is not None:
            lo, hi = scan.intensity_limits
            xml_parts.append(
                '<intensityLimits type="Structure">'
                f'<intensityMinimum type="Float">{lo}</intensityMinimum>'
                f'<intensityMaximum type="Float">{hi}</intensityMaximum>'
                "</intensityLimits>"
            )
        if scan.color_limits is not None:
            r_lim, g_lim, b_lim = scan.color_limits
            xml_parts.append(
                '<colorLimits type="Structure">'
                f'<colorRedMinimum type="Float">{r_lim[0]}</colorRedMinimum>'
                f'<colorRedMaximum type="Float">{r_lim[1]}</colorRedMaximum>'
                f'<colorGreenMinimum type="Float">{g_lim[0]}</colorGreenMinimum>'
                f'<colorGreenMaximum type="Float">{g_lim[1]}</colorGreenMaximum>'
                f'<colorBlueMinimum type="Float">{b_lim[0]}</colorBlueMinimum>'
                f'<colorBlueMaximum type="Float">{b_lim[1]}</colorBlueMaximum>'
                "</colorLimits>"
            )
        xml_parts.append(
            f'<points type="CompressedVector" fileOffset="{sec_phys}" recordCount="{n_records}">'
        )
        xml_parts.append('<prototype type="Structure">')
        for field in scan.fields:
            tag = field.xml_tag or field.name
            if field.kind == "Float":
                prec = "double" if field.double else "single"
                bounds_attr = ""
                if field.float_min is not None and field.float_max is not None:
                    bounds_attr = f' minimum="{field.float_min}" maximum="{field.float_max}"'
                xml_parts.append(f'<{tag} type="Float" precision="{prec}"{bounds_attr}/>')
            elif field.kind == "ScaledInteger":
                xml_parts.append(
                    f'<{tag} type="ScaledInteger" minimum="{field.minimum}" '
                    f'maximum="{field.maximum}" scale="{field.scale}" offset="{field.offset}"/>'
                )
            else:
                xml_parts.append(
                    f'<{tag} type="Integer" minimum="{field.minimum}" maximum="{field.maximum}"/>'
                )
        xml_parts.append("</prototype>")
        xml_parts.append('<codecs type="Vector" allowHeterogeneousChildren="1"/>')
        xml_parts.append("</points></vectorChild>")
    xml_parts.append("</data3D>")

    xml_parts.append('<images2D type="Vector" allowHeterogeneousChildren="1">')
    for img, (blob_phys, mask_phys) in zip(image_entries, image_offsets, strict=True):
        xml_parts.append('<vectorChild type="Structure">')
        xml_parts.append(f'<guid type="String">{escape(img.guid)}</guid>')
        xml_parts.append(f'<name type="String">{escape(img.name)}</name>')
        if img.associated_data3d_guid:
            xml_parts.append(
                f'<associatedData3DGuid type="String">'
                f"{escape(img.associated_data3d_guid)}</associatedData3DGuid>"
            )
        if img.sensor_vendor:
            xml_parts.append(
                f'<sensorVendor type="String">{escape(img.sensor_vendor)}</sensorVendor>'
            )
        if img.sensor_model:
            xml_parts.append(f'<sensorModel type="String">{escape(img.sensor_model)}</sensorModel>')
        if not img.omit_pose:
            xml_parts.append(_pose_xml(img.rotation, img.translation))
        rep_xml_name = (
            "visualReferenceRepresentation"
            if img.representation == "visual_reference"
            else f"{img.representation}Representation"
        )
        xml_parts.append(f'<{rep_xml_name} type="Structure">')
        xml_parts.append(f'<imageWidth type="Integer">{img.width}</imageWidth>')
        xml_parts.append(f'<imageHeight type="Integer">{img.height}</imageHeight>')
        xml_parts.append(
            f'<{img.image_format}Image type="Blob" fileOffset="{blob_phys}" '
            f'length="{len(img.payload)}"/>'
        )
        if img.mask_payload is not None and mask_phys is not None:
            xml_parts.append(
                f'<imageMask type="Blob" fileOffset="{mask_phys}" '
                f'length="{len(img.mask_payload)}"/>'
            )
        intr = img.intrinsics or {}
        for dict_k, xml_k in (
            ("focal_length_m", "focalLength"),
            ("pixel_width", "pixelWidth"),
            ("pixel_height", "pixelHeight"),
            ("cx", "principalPointX"),
            ("cy", "principalPointY"),
            ("radius_m", "radius"),
        ):
            if dict_k in intr:
                xml_parts.append(f'<{xml_k} type="Float">{intr[dict_k]}</{xml_k}>')
        xml_parts.append(f"</{rep_xml_name}>")
        xml_parts.append("</vectorChild>")
    xml_parts.append("</images2D>")
    xml_parts.append("</e57Root>")

    xml_bytes = (
        raw_xml_override if raw_xml_override is not None else "".join(xml_parts).encode("utf-8")
    )
    xml_logical = len(logical)
    xml_phys = _logical_to_physical(xml_logical)
    logical.extend(xml_bytes)

    n_pages = (len(logical) + PAYLOAD_SIZE - 1) // PAYLOAD_SIZE
    phys_len = n_pages * PAGE_SIZE
    struct.pack_into(
        "<8sIIQQQQ",
        logical,
        0,
        b"ASTM-E57",
        1,
        0,
        phys_len,
        xml_phys,
        len(xml_bytes),
        PAGE_SIZE,
    )
    pad_needed = n_pages * PAYLOAD_SIZE - len(logical)
    if pad_needed:
        logical.extend(b"\x00" * pad_needed)

    paged_out = bytearray(phys_len)
    for page_idx in range(n_pages):
        src_start = page_idx * PAYLOAD_SIZE
        dst_start = page_idx * PAGE_SIZE
        page_payload = memoryview(logical)[src_start : src_start + PAYLOAD_SIZE]
        paged_out[dst_start : dst_start + PAYLOAD_SIZE] = page_payload
        crc = crc32c(page_payload)
        struct.pack_into(">I", paged_out, dst_start + PAYLOAD_SIZE, crc)

    path.write_bytes(paged_out)
    return path
