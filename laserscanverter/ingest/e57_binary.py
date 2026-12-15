from __future__ import annotations

import io
import logging
import os
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np

google_crc32c: ModuleType | None
try:
    google_crc32c = import_module("google_crc32c")
except ImportError:
    google_crc32c = None

logger = logging.getLogger(__name__)

E57_SIGNATURE = b"ASTM-E57"
HEADER_SIZE_BYTES = 48
MIN_PAGE_SIZE_BYTES = 64
CRC_TRAILER_BYTES = 4
CRC32C_POLY_REFLECTED = 0x82F63B78
COMPRESSED_VECTOR_SECTION_ID = 1
COMPRESSED_VECTOR_HEADER_BYTES = 32
BLOB_SECTION_ID = 0
BLOB_HEADER_BYTES = 16
PACKET_INDEX = 0
PACKET_DATA = 1
PACKET_IGNORED = 2
DEFAULT_BLOCK_PAGES = 256
MAX_XML_BYTES = 64 * 1024 * 1024
VERIFY_CRC_MODES = ("header_xml", "full", "none")

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_IMAGE_REPRESENTATIONS = ("pinhole", "spherical", "cylindrical", "visualReference")


def _build_crc32c_table() -> tuple[int, ...]:
    entries: list[int] = []
    for byte_val in range(256):
        crc = byte_val
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ CRC32C_POLY_REFLECTED
            else:
                crc >>= 1
        entries.append(crc)
    return tuple(entries)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c_python(payload: bytes | bytearray | memoryview) -> int:
    """Compute Castagnoli CRC32C in pure Python (fallback when google-crc32c is absent)."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte_int in memoryview(payload):
        crc = table[(crc ^ byte_int) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def crc32c(payload: bytes | bytearray | memoryview) -> int:
    """Compute Castagnoli CRC32C, dispatching to native google-crc32c when available."""
    if google_crc32c is not None:
        if isinstance(payload, (memoryview, bytearray)):
            payload = bytes(payload)
        return int(google_crc32c.value(payload))
    return crc32c_python(payload)


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1].split(":", 1)[-1]


def _tag_namespace(tag: str) -> tuple[str | None, str]:
    if tag.startswith("{") and "}" in tag:
        uri, rest = tag[1:].split("}", 1)
        return uri, rest.split(":", 1)[-1]
    return None, tag.split(":", 1)[-1]


def _find_child(parent: ET.Element, name: str) -> ET.Element | None:
    for child in parent:
        if _local_tag(child.tag) == name:
            return child
    return None


def _parse_scalar_number(node: ET.Element, default: float = 0.0) -> float:
    kind = node.get("type")
    text = (node.text or "").strip()
    if kind == "ScaledInteger":
        raw_int = int(text) if text else 0
        scale = float(node.get("scale", "1.0"))
        offset = float(node.get("offset", "0.0"))
        return raw_int * scale + offset
    return float(text) if text else default


def _parse_scalar_int(node: ET.Element, default: int = 0) -> int:
    text = (node.text or "").strip()
    return int(text) if text else default


def _parse_scalar_text(node: ET.Element, child_name: str) -> str | None:
    child = _find_child(node, child_name)
    if child is None or child.text is None:
        return None
    stripped = child.text.strip()
    return stripped or None


@dataclass(frozen=True)
class E57FileHeader:
    major_version: int
    minor_version: int
    file_physical_length: int
    xml_physical_offset: int
    xml_logical_length: int
    page_size: int
    payload_size: int
    actual_file_size: int
    is_truncated: bool


@dataclass(frozen=True)
class RawFieldSpec:
    name: str
    raw_tag: str
    namespace_uri: str | None
    kind: str
    double: bool = False
    minimum: int = 0
    maximum: int = 0
    scale: float = 1.0
    offset: float = 0.0
    float_min: float | None = None
    float_max: float | None = None

    @property
    def bits(self) -> int:
        if self.kind == "Float":
            return 64 if self.double else 32
        span = self.maximum - self.minimum
        return span.bit_length() if span > 0 else 0


@dataclass(frozen=True)
class RawScanHeader:
    index: int
    guid: str | None
    name: str | None
    description: str | None
    sensor_vendor: str | None
    sensor_model: str | None
    sensor_software_version: str | None
    point_count: int
    file_offset: int
    fields: tuple[RawFieldSpec, ...]
    rotation: tuple[float, float, float, float] | None
    translation: tuple[float, float, float] | None
    has_pose_node: bool
    index_bounds: dict[str, int]
    spherical_bounds: dict[str, float]
    cartesian_bounds: dict[str, float]
    intensity_limits: tuple[float, float] | None
    color_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None


@dataclass(frozen=True)
class RawImageHeader:
    index: int
    guid: str | None
    name: str | None
    associated_data3d_guid: str | None
    sensor_vendor: str | None
    sensor_model: str | None
    representation: str
    image_format: str
    width: int
    height: int
    rotation: tuple[float, float, float, float] | None
    translation: tuple[float, float, float] | None
    has_pose_node: bool
    intrinsics: dict[str, float]
    blob_physical_offset: int | None
    blob_byte_length: int
    mask_physical_offset: int | None
    mask_byte_length: int | None


@dataclass(frozen=True)
class ParsedE57Xml:
    format_name: str | None
    guid: str | None
    version_major: int
    version_minor: int
    library_version: str | None
    coordinate_metadata: str | None
    extensions: dict[str, str]
    scans: tuple[RawScanHeader, ...]
    images: tuple[RawImageHeader, ...]


class PagedLogicalStream:
    """Page-aligned ASTM E2807 reader translating physical offsets to CRC-stripped streams."""

    def __init__(self, path: str | Path, *, verify_crc: str = "header_xml") -> None:
        if verify_crc not in VERIFY_CRC_MODES:
            raise ValueError(f"unsupported verify_crc mode {verify_crc!r}; use {VERIFY_CRC_MODES}")
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"E57 file not found: {file_path}")
        self.path = file_path
        self.verify_crc = verify_crc
        self._fh = open(file_path, "rb")
        try:
            self.header = self._read_header()
            if verify_crc == "full" and google_crc32c is None:
                logger.warning(
                    "google-crc32c not installed; full CRC32C verification uses pure Python"
                )
            if verify_crc != "none":
                self.read_logical(0, self.header.payload_size, check_crc=True)
            self.xml_bytes = self.read_logical(
                self.header.xml_physical_offset,
                self.header.xml_logical_length,
                check_crc=verify_crc != "none",
            )
        except (OSError, ValueError, struct.error):
            self._fh.close()
            raise

    def __enter__(self) -> PagedLogicalStream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def _read_header(self) -> E57FileHeader:
        actual_size = os.fstat(self._fh.fileno()).st_size
        if actual_size < HEADER_SIZE_BYTES:
            raise ValueError(
                f"{self.path.name}: truncated 48-byte E57 header ({actual_size} bytes)"
            )
        self._fh.seek(0)
        head = self._fh.read(HEADER_SIZE_BYTES)
        sig, maj, min_ver, phys_len, xml_off, xml_len, page_sz = struct.unpack(
            "<8sIIQQQQ",
            head,
        )
        if sig != E57_SIGNATURE:
            raise ValueError(f"{self.path.name}: invalid E57 signature {sig!r}")
        if maj != 1:
            raise ValueError(f"{self.path.name}: unsupported E57 major version {maj}")
        if page_sz < MIN_PAGE_SIZE_BYTES:
            raise ValueError(f"{self.path.name}: invalid E57 pageSize {page_sz}")
        is_truncated = actual_size < phys_len
        if not is_truncated and phys_len % page_sz != 0:
            raise ValueError(
                f"{self.path.name}: filePhysicalLength {phys_len} "
                f"not divisible by pageSize {page_sz}"
            )
        if xml_len > MAX_XML_BYTES:
            raise ValueError(f"{self.path.name}: xmlLogicalLength {xml_len} exceeds limit")
        if xml_off >= actual_size:
            raise ValueError(
                f"{self.path.name}: xmlPhysicalOffset {xml_off} beyond EOF {actual_size}"
            )
        return E57FileHeader(
            major_version=maj,
            minor_version=min_ver,
            file_physical_length=phys_len,
            xml_physical_offset=xml_off,
            xml_logical_length=xml_len,
            page_size=page_sz,
            payload_size=page_sz - CRC_TRAILER_BYTES,
            actual_file_size=actual_size,
            is_truncated=is_truncated,
        )

    def physical_to_logical(self, phys_offset: int) -> int:
        page_sz = self.header.page_size
        payload_sz = self.header.payload_size
        page_idx, in_page = divmod(phys_offset, page_sz)
        if in_page >= payload_sz:
            raise ValueError(f"physical offset {phys_offset} lands inside CRC trailer")
        return page_idx * payload_sz + in_page

    def logical_to_physical(self, logical_offset: int) -> int:
        page_idx, in_page = divmod(logical_offset, self.header.payload_size)
        return page_idx * self.header.page_size + in_page

    def _verify_pages(self, pages: np.ndarray, first_page: int) -> None:
        payload_sz = self.header.payload_size
        page_sz = self.header.page_size
        # ASTM E2807 stores per-page CRC32C trailers in big-endian byte order.
        stored_crcs = pages[:, payload_sz:page_sz].view(">u4").ravel()
        for row_idx in range(len(pages)):
            computed = crc32c(memoryview(pages[row_idx, :payload_sz]))
            expected = int(stored_crcs[row_idx])
            if computed != expected:
                raise ValueError(
                    f"{self.path.name}: CRC32C mismatch on page {first_page + row_idx} "
                    f"(expected 0x{expected:08x}, got 0x{computed:08x})"
                )

    def read_logical(
        self,
        phys_offset: int,
        logical_length: int,
        *,
        check_crc: bool | None = None,
    ) -> bytes:
        """Read logical_length CRC-stripped bytes starting at phys_offset."""
        if phys_offset < 0 or logical_length < 0:
            raise ValueError(
                f"invalid logical read offsets: phys_offset={phys_offset}, len={logical_length}"
            )
        if logical_length == 0:
            return b""
        page_sz = self.header.page_size
        payload_sz = self.header.payload_size
        first_page, in_page = divmod(phys_offset, page_sz)
        if in_page >= payload_sz:
            raise ValueError(f"physical offset {phys_offset} lands inside CRC trailer")
        n_pages = (in_page + logical_length + payload_sz - 1) // payload_sz
        self._fh.seek(first_page * page_sz)
        raw_bytes = self._fh.read(n_pages * page_sz)
        if len(raw_bytes) < n_pages * page_sz:
            raise ValueError(
                f"{self.path.name}: unexpected EOF reading {n_pages * page_sz} bytes "
                f"at physical offset {first_page * page_sz} (got {len(raw_bytes)})"
            )
        pages = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_pages, page_sz)
        should_check = self.verify_crc == "full" if check_crc is None else check_crc
        if should_check:
            self._verify_pages(pages, first_page)
        logical = np.ascontiguousarray(pages[:, :payload_sz]).ravel()
        return bytes(memoryview(logical)[in_page : in_page + logical_length])

    def iter_logical_blocks(
        self,
        phys_offset: int,
        max_logical_bytes: int,
        *,
        block_pages: int = DEFAULT_BLOCK_PAGES,
        check_crc: bool | None = None,
        allow_truncated: bool = False,
    ) -> Iterator[bytes]:
        """Yield up to max_logical_bytes CRC-stripped payload blocks starting at phys_offset."""
        if max_logical_bytes <= 0:
            return
        page_sz = self.header.page_size
        payload_sz = self.header.payload_size
        first_page, in_page = divmod(phys_offset, page_sz)
        if in_page >= payload_sz:
            raise ValueError(f"physical offset {phys_offset} lands inside CRC trailer")
        should_check = self.verify_crc == "full" if check_crc is None else check_crc
        self._fh.seek(first_page * page_sz)
        read_buf = bytearray(block_pages * page_sz)
        remaining = max_logical_bytes
        page_cursor = first_page
        first_block = True

        while remaining > 0:
            pages_needed = (
                (in_page if first_block else 0) + remaining + payload_sz - 1
            ) // payload_sz
            take_pages = min(block_pages, pages_needed)
            target_bytes = take_pages * page_sz
            n_read = self._fh.readinto(memoryview(read_buf)[:target_bytes])
            if not n_read:
                if not allow_truncated:
                    raise ValueError(
                        f"{self.path.name}: unexpected EOF at page {page_cursor} "
                        f"with {remaining} logical bytes remaining"
                    )
                return
            full_pages = n_read // page_sz
            if full_pages == 0:
                if not allow_truncated:
                    raise ValueError(
                        f"{self.path.name}: partial page ({n_read} bytes) at page {page_cursor}"
                    )
                return
            pages = np.frombuffer(read_buf, dtype=np.uint8, count=full_pages * page_sz).reshape(
                full_pages,
                page_sz,
            )
            if should_check:
                self._verify_pages(pages, page_cursor)
            payload_bytes = np.ascontiguousarray(pages[:, :payload_sz]).tobytes()
            del pages
            start_off = in_page if first_block else 0
            first_block = False
            chunk = payload_bytes[start_off : start_off + remaining]
            if not chunk:
                return
            yield chunk
            remaining -= len(chunk)
            page_cursor += full_pages
            if n_read < target_bytes:
                if remaining > 0 and not allow_truncated:
                    raise ValueError(
                        f"{self.path.name}: truncated stream with {remaining} logical bytes left"
                    )
                return


def _parse_pose(
    parent: ET.Element,
) -> tuple[
    bool,
    tuple[float, float, float, float] | None,
    tuple[float, float, float] | None,
]:
    pose = _find_child(parent, "pose")
    if pose is None:
        return False, None, None
    rot_el = _find_child(pose, "rotation")
    tr_el = _find_child(pose, "translation")
    rot: tuple[float, float, float, float] | None = None
    if rot_el is not None:
        comp: dict[str, float] = {}
        for comp_name, default in (("w", 1.0), ("x", 0.0), ("y", 0.0), ("z", 0.0)):
            child = _find_child(rot_el, comp_name)
            # Present empty XML tags like <w type="Float"/> represent 0.0, not default 1.0.
            comp[comp_name] = _parse_scalar_number(child, 0.0) if child is not None else default
        rot = (comp["w"], comp["x"], comp["y"], comp["z"])
    tr: tuple[float, float, float] | None = None
    if tr_el is not None:
        coords: dict[str, float] = {}
        for axis in ("x", "y", "z"):
            child = _find_child(tr_el, axis)
            coords[axis] = _parse_scalar_number(child, 0.0) if child is not None else 0.0
        tr = (coords["x"], coords["y"], coords["z"])
    return True, rot, tr


def _parse_field_spec(el: ET.Element) -> RawFieldSpec:
    uri, name = _tag_namespace(el.tag)
    kind = el.get("type", "")
    if kind == "Float":
        double = el.get("precision", "double") != "single"
        fmin_attr = el.get("minimum")
        fmax_attr = el.get("maximum")
        return RawFieldSpec(
            name=name,
            raw_tag=el.tag,
            namespace_uri=uri,
            kind="Float",
            double=double,
            float_min=float(fmin_attr) if fmin_attr is not None else None,
            float_max=float(fmax_attr) if fmax_attr is not None else None,
        )
    if kind in ("Integer", "ScaledInteger"):
        lo = int(el.get("minimum", "0"))
        hi = int(el.get("maximum", "0"))
        if hi < lo:
            raise ValueError(f"field {name!r}: maximum {hi} < minimum {lo}")
        scale = float(el.get("scale", "1.0")) if kind == "ScaledInteger" else 1.0
        offset = float(el.get("offset", "0.0")) if kind == "ScaledInteger" else 0.0
        return RawFieldSpec(
            name=name,
            raw_tag=el.tag,
            namespace_uri=uri,
            kind=kind,
            minimum=lo,
            maximum=hi,
            scale=scale,
            offset=offset,
        )
    raise ValueError(f"unsupported E57 point prototype type {kind!r} on field {name!r}")


def _parse_limits_pair(
    parent: ET.Element,
    lo_name: str,
    hi_name: str,
) -> tuple[float, float] | None:
    lo_el = _find_child(parent, lo_name)
    hi_el = _find_child(parent, hi_name)
    if lo_el is None or hi_el is None:
        return None
    return (_parse_scalar_number(lo_el), _parse_scalar_number(hi_el))


def _parse_scan_node(index: int, scan_el: ET.Element) -> RawScanHeader:
    pts_el = _find_child(scan_el, "points")
    if pts_el is None:
        raise ValueError(f"data3D[{index}]: missing points CompressedVector")
    proto_el = _find_child(pts_el, "prototype")
    if proto_el is None:
        raise ValueError(f"data3D[{index}]: missing points prototype")
    codecs_el = _find_child(pts_el, "codecs")
    if codecs_el is not None:
        for codec_child in codecs_el:
            codec_name = _parse_scalar_text(codec_child, "name") or _local_tag(codec_child.tag)
            if "bitpack" not in codec_name.lower():
                raise ValueError(f"data3D[{index}]: unsupported E57 codec {codec_name!r}")

    fields = tuple(_parse_field_spec(field_el) for field_el in proto_el)
    has_pose_node, rot, tr = _parse_pose(scan_el)

    idx_bounds: dict[str, int] = {}
    ib_el = _find_child(scan_el, "indexBounds")
    if ib_el is not None:
        for child in ib_el:
            idx_bounds[_local_tag(child.tag)] = _parse_scalar_int(child)

    sph_bounds: dict[str, float] = {}
    sb_el = _find_child(scan_el, "sphericalBounds")
    if sb_el is not None:
        for child in sb_el:
            sph_bounds[_local_tag(child.tag)] = _parse_scalar_number(child)

    cart_bounds: dict[str, float] = {}
    cb_el = _find_child(scan_el, "cartesianBounds")
    if cb_el is not None:
        for child in cb_el:
            cart_bounds[_local_tag(child.tag)] = _parse_scalar_number(child)

    int_limits: tuple[float, float] | None = None
    il_el = _find_child(scan_el, "intensityLimits")
    if il_el is not None:
        int_limits = _parse_limits_pair(il_el, "intensityMinimum", "intensityMaximum")

    col_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    cl_el = _find_child(scan_el, "colorLimits")
    if cl_el is not None:
        r_lim = _parse_limits_pair(cl_el, "colorRedMinimum", "colorRedMaximum")
        g_lim = _parse_limits_pair(cl_el, "colorGreenMinimum", "colorGreenMaximum")
        b_lim = _parse_limits_pair(cl_el, "colorBlueMinimum", "colorBlueMaximum")
        if r_lim is not None and g_lim is not None and b_lim is not None:
            col_limits = (r_lim, g_lim, b_lim)

    return RawScanHeader(
        index=index,
        guid=_parse_scalar_text(scan_el, "guid"),
        name=_parse_scalar_text(scan_el, "name"),
        description=_parse_scalar_text(scan_el, "description"),
        sensor_vendor=_parse_scalar_text(scan_el, "sensorVendor"),
        sensor_model=_parse_scalar_text(scan_el, "sensorModel"),
        sensor_software_version=_parse_scalar_text(scan_el, "sensorSoftwareVersion"),
        point_count=int(pts_el.get("recordCount", "0")),
        file_offset=int(pts_el.get("fileOffset", "0")),
        fields=fields,
        rotation=rot,
        translation=tr,
        has_pose_node=has_pose_node,
        index_bounds=idx_bounds,
        spherical_bounds=sph_bounds,
        cartesian_bounds=cart_bounds,
        intensity_limits=int_limits,
        color_limits=col_limits,
    )


def _parse_image_node(index: int, img_el: ET.Element) -> RawImageHeader:
    has_pose_node, rot, tr = _parse_pose(img_el)
    rep_kind = ""
    img_fmt = ""
    width = 0
    height = 0
    blob_off: int | None = None
    blob_len = 0
    mask_off: int | None = None
    mask_len: int | None = None
    intrinsics: dict[str, float] = {}

    for candidate in _IMAGE_REPRESENTATIONS:
        rep_el = _find_child(img_el, f"{candidate}Representation")
        if rep_el is None:
            continue
        rep_kind = "visual_reference" if candidate == "visualReference" else candidate
        for fmt in ("jpeg", "png"):
            blob_el = _find_child(rep_el, f"{fmt}Image")
            if blob_el is not None:
                img_fmt = fmt
                blob_off = int(blob_el.get("fileOffset", "0"))
                blob_len = int(blob_el.get("length", "0"))
                break
        mask_el = _find_child(rep_el, "imageMask")
        if mask_el is not None:
            mask_off = int(mask_el.get("fileOffset", "0"))
            mask_len = int(mask_el.get("length", "0"))
        w_el = _find_child(rep_el, "imageWidth")
        h_el = _find_child(rep_el, "imageHeight")
        width = _parse_scalar_int(w_el) if w_el is not None else 0
        height = _parse_scalar_int(h_el) if h_el is not None else 0
        for xml_key, dict_key in (
            ("focalLength", "focal_length_m"),
            ("pixelWidth", "pixel_width"),
            ("pixelHeight", "pixel_height"),
            ("principalPointX", "cx"),
            ("principalPointY", "cy"),
            ("radius", "radius_m"),
        ):
            param_el = _find_child(rep_el, xml_key)
            if param_el is not None:
                intrinsics[dict_key] = _parse_scalar_number(param_el)
        break

    return RawImageHeader(
        index=index,
        guid=_parse_scalar_text(img_el, "guid"),
        name=_parse_scalar_text(img_el, "name"),
        associated_data3d_guid=_parse_scalar_text(img_el, "associatedData3DGuid"),
        sensor_vendor=_parse_scalar_text(img_el, "sensorVendor"),
        sensor_model=_parse_scalar_text(img_el, "sensorModel"),
        representation=rep_kind,
        image_format=img_fmt,
        width=width,
        height=height,
        rotation=rot,
        translation=tr,
        has_pose_node=has_pose_node,
        intrinsics=intrinsics,
        blob_physical_offset=blob_off,
        blob_byte_length=blob_len,
        mask_physical_offset=mask_off,
        mask_byte_length=mask_len,
    )


def parse_e57_xml(xml_bytes: bytes) -> ParsedE57Xml:
    """Parse E57 XML header into raw scan and image descriptors; rejects DTD/entity trees."""
    lowered = xml_bytes.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise ValueError("E57 XML DTD and entity declarations are rejected")

    extensions: dict[str, str] = {}
    try:
        for _, ns_pair in ET.iterparse(io.BytesIO(xml_bytes), events=("start-ns",)):
            prefix, uri = ns_pair
            if prefix:
                extensions[prefix] = uri

        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"malformed E57 XML: {exc}") from exc
    if _local_tag(root.tag) != "e57Root":
        raise ValueError(f"unexpected E57 XML root tag {root.tag!r}")

    maj_el = _find_child(root, "versionMajor")
    min_el = _find_child(root, "versionMinor")
    data3d_el = _find_child(root, "data3D")
    images2d_el = _find_child(root, "images2D")

    scans = (
        tuple(_parse_scan_node(idx, scan_el) for idx, scan_el in enumerate(data3d_el))
        if data3d_el is not None
        else ()
    )
    images = (
        tuple(_parse_image_node(idx, img_el) for idx, img_el in enumerate(images2d_el))
        if images2d_el is not None
        else ()
    )
    return ParsedE57Xml(
        format_name=_parse_scalar_text(root, "formatName"),
        guid=_parse_scalar_text(root, "guid"),
        version_major=_parse_scalar_int(maj_el, 1) if maj_el is not None else 1,
        version_minor=_parse_scalar_int(min_el, 0) if min_el is not None else 0,
        library_version=_parse_scalar_text(root, "e57LibraryVersion"),
        coordinate_metadata=_parse_scalar_text(root, "coordinateMetadata"),
        extensions=extensions,
        scans=scans,
        images=images,
    )


def read_blob_bytes(
    paged: PagedLogicalStream,
    blob_physical_offset: int,
    blob_byte_length: int,
) -> bytes:
    """Read raw JPEG/PNG payload bytes from an ASTM E2807 BlobSection."""
    if blob_byte_length < 0:
        raise ValueError(f"invalid blob length {blob_byte_length}")
    section_bytes = paged.read_logical(blob_physical_offset, BLOB_HEADER_BYTES + blob_byte_length)
    sec_id, _, sec_logical_len = struct.unpack("<B7sQ", section_bytes[:BLOB_HEADER_BYTES])
    if sec_id != BLOB_SECTION_ID:
        raise ValueError(
            f"unexpected BlobSection id {sec_id} at physical offset {blob_physical_offset}"
        )
    required = BLOB_HEADER_BYTES + blob_byte_length
    if sec_logical_len < required:
        raise ValueError(f"BlobSection length {sec_logical_len} smaller than {required}")
    return section_bytes[BLOB_HEADER_BYTES:required]


def _integer_dtype(minimum: int, maximum: int) -> np.dtype[np.integer]:
    if minimum >= 0:
        if maximum <= 0xFF:
            return np.dtype(np.uint8)
        if maximum <= 0xFFFF:
            return np.dtype(np.uint16)
        if maximum <= 0x7FFFFFFF:
            return np.dtype(np.int32)
        return np.dtype(np.int64)
    if minimum >= -128 and maximum <= 127:
        return np.dtype(np.int8)
    if minimum >= -32768 and maximum <= 32767:
        return np.dtype(np.int16)
    if minimum >= -0x80000000 and maximum <= 0x7FFFFFFF:
        return np.dtype(np.int32)
    return np.dtype(np.int64)


def _unpack_bitpack_column(
    spec: RawFieldSpec,
    raw_bytes: bytearray,
    bit_offset: int,
    count: int,
) -> tuple[np.ndarray, int]:
    if count == 0:
        if spec.kind == "Float":
            dtype = np.dtype(np.float64 if spec.double else np.float32)
        elif spec.kind == "ScaledInteger":
            dtype = np.dtype(np.float64)
        else:
            dtype = _integer_dtype(spec.minimum, spec.maximum)
        return np.empty(0, dtype=dtype), bit_offset

    if spec.bits == 0:
        raw_bytes.clear()
        if spec.kind == "ScaledInteger":
            const_float = spec.minimum * spec.scale + spec.offset
            return np.full(count, const_float, dtype=np.float64), 0
        int_dtype = _integer_dtype(spec.minimum, spec.maximum)
        return np.full(count, spec.minimum, dtype=int_dtype), 0

    if spec.kind == "Float":
        width = 8 if spec.double else 4
        nbytes = count * width
        arr = np.frombuffer(raw_bytes, dtype="<f8" if spec.double else "<f4", count=count).copy()
        del raw_bytes[:nbytes]
        return arr, 0

    bits = spec.bits
    if bits > 63:
        raise ValueError(f"field {spec.name!r}: bit width {bits} exceeds 63-bit ASTM limit")

    if bit_offset == 0 and bits in (8, 16, 32):
        if spec.kind == "Integer" and spec.minimum == 0 and bits in (8, 16):
            direct_dtype = "<u1" if bits == 8 else "<u2"
            nbytes = count * (bits // 8)
            arr = np.frombuffer(raw_bytes, dtype=direct_dtype, count=count).copy()
            del raw_bytes[:nbytes]
            return arr, 0
        dtype_map = {8: "<u1", 16: "<u2", 32: "<u4"}
        nbytes = count * (bits // 8)
        unsigned = np.frombuffer(raw_bytes, dtype=dtype_map[bits], count=count).astype(np.uint64)
        del raw_bytes[:nbytes]
        new_bit_offset = 0
    else:
        total_bits = bit_offset + count * bits
        bytes_needed = (total_bits + 7) // 8
        pad_bytes = max(0, bytes_needed + 8 - len(raw_bytes))
        if pad_bytes:
            raw_bytes.extend(b"\x00" * pad_bytes)
        start = bit_offset + np.arange(count, dtype=np.int64) * bits
        byte_idx = start >> 3
        bit_shift = (start & 7).astype(np.uint64)
        u64_view = np.ndarray(
            shape=(len(raw_bytes) - 7,),
            dtype="<u8",
            buffer=raw_bytes,
            strides=(1,),
        )
        if bits <= 57:
            mask = np.uint64((1 << bits) - 1)
            unsigned = (u64_view[byte_idx] >> bit_shift) & mask
        else:
            # Split 58-63 bit fields across two 32-bit reads because bit_shift + bits > 64.
            lo_part = (u64_view[byte_idx] >> bit_shift) & np.uint64(0xFFFFFFFF)
            start_hi = start + 32
            hi_mask = np.uint64((1 << (bits - 32)) - 1)
            hi_part = (u64_view[start_hi >> 3] >> (start_hi & 7).astype(np.uint64)) & hi_mask
            unsigned = lo_part | (hi_part << np.uint64(32))
        del u64_view
        if pad_bytes:
            del raw_bytes[-pad_bytes:]
        del raw_bytes[: total_bits >> 3]
        new_bit_offset = total_bits & 7

    min_u64 = np.uint64(spec.minimum & _U64_MASK)
    with np.errstate(over="ignore"):
        signed_q = (unsigned + min_u64).view(np.int64)
    if spec.kind == "ScaledInteger":
        return signed_q.astype(np.float64) * spec.scale + spec.offset, new_bit_offset
    int_dtype = _integer_dtype(spec.minimum, spec.maximum)
    if int_dtype != np.dtype(np.int64):
        return signed_q.astype(int_dtype), new_bit_offset
    return signed_q, new_bit_offset


def _available_records(spec: RawFieldSpec, raw_len: int, bit_offset: int, max_records: int) -> int:
    if spec.bits == 0:
        return max_records
    if spec.kind == "Float":
        width = 8 if spec.double else 4
        return raw_len // width
    avail_bits = raw_len * 8 - bit_offset
    return max(0, avail_bits // spec.bits)


def iter_compressed_vector(
    paged: PagedLogicalStream,
    scan: RawScanHeader,
    field_names: tuple[str, ...],
    chunk_size: int = 2_000_000,
    *,
    allow_truncated: bool = False,
) -> Iterator[dict[str, np.ndarray]]:
    """Stream selected point columns from a Data3D CompressedVector in batches <= chunk_size."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if scan.point_count == 0:
        return

    sec_hdr = paged.read_logical(scan.file_offset, COMPRESSED_VECTOR_HEADER_BYTES)
    sec_id, _, sec_logical_len, data_phys_off, _ = struct.unpack("<B7sQQQ", sec_hdr)
    if sec_id != COMPRESSED_VECTOR_SECTION_ID:
        raise ValueError(f"scan {scan.index}: expected CompressedVectorSection id 1, got {sec_id}")

    sec_logical_off = paged.physical_to_logical(scan.file_offset)
    data_logical_off = paged.physical_to_logical(data_phys_off)
    if data_logical_off < sec_logical_off:
        raise ValueError(
            f"scan {scan.index}: dataPhysicalOffset {data_phys_off} "
            f"precedes section {scan.file_offset}"
        )
    max_data_logical = sec_logical_len - (data_logical_off - sec_logical_off)

    name_set = set(field_names)
    selected: list[tuple[int, RawFieldSpec]] = [
        (idx, spec) for idx, spec in enumerate(scan.fields) if spec.name in name_set
    ]
    n_streams = len(scan.fields)
    col_raw: dict[int, bytearray] = {idx: bytearray() for idx, _ in selected}
    col_bit_off: dict[int, int] = {idx: 0 for idx, _ in selected}

    # Each field in ASTM E2807 is one continuous LSB-first bitstream spanning DataPackets.
    packet_stream = paged.iter_logical_blocks(
        data_phys_off,
        max_data_logical,
        allow_truncated=allow_truncated,
    )
    pkt_buf = bytearray()
    pkt_pos = 0
    records_yielded = 0
    total_records = scan.point_count

    def ensure_packet_bytes(needed: int) -> bool:
        nonlocal pkt_pos
        while len(pkt_buf) - pkt_pos < needed:
            if pkt_pos > 262_144:
                del pkt_buf[:pkt_pos]
                pkt_pos = 0
            nxt = next(packet_stream, None)
            if nxt is None:
                return False
            pkt_buf.extend(nxt)
        return True

    def ready_count() -> int:
        remaining = total_records - records_yielded
        if not selected:
            return remaining
        return min(
            remaining,
            min(
                _available_records(spec, len(col_raw[idx]), col_bit_off[idx], remaining)
                for idx, spec in selected
            ),
        )

    def emit_batch(n_emit: int) -> dict[str, np.ndarray]:
        batch: dict[str, np.ndarray] = {}
        for idx, spec in selected:
            arr, new_off = _unpack_bitpack_column(spec, col_raw[idx], col_bit_off[idx], n_emit)
            col_bit_off[idx] = new_off
            batch[spec.name] = arr
        return batch

    while records_yielded < total_records:
        if not ensure_packet_bytes(4):
            break
        ptype = pkt_buf[pkt_pos]
        plen = struct.unpack_from("<H", pkt_buf, pkt_pos + 2)[0] + 1
        if not ensure_packet_bytes(plen):
            break

        if ptype == PACKET_DATA:
            if plen < 6:
                raise ValueError(f"scan {scan.index}: corrupt DataPacket length {plen}")
            bcount = struct.unpack_from("<H", pkt_buf, pkt_pos + 4)[0]
            if bcount == 0:
                pkt_pos += plen
                break
            if bcount != n_streams:
                raise ValueError(
                    f"scan {scan.index}: DataPacket has {bcount} streams, prototype has {n_streams}"
                )
            hdr_len = 6 + 2 * bcount
            if hdr_len > plen:
                raise ValueError(
                    f"scan {scan.index}: DataPacket header {hdr_len} exceeds length {plen}"
                )
            blens = struct.unpack_from(f"<{bcount}H", pkt_buf, pkt_pos + 6)
            if hdr_len + sum(blens) > plen:
                raise ValueError(
                    f"scan {scan.index}: DataPacket payload lengths exceed packet length {plen}"
                )
            if sum(blens) == 0:
                pkt_pos += plen
                break
            cursor = pkt_pos + hdr_len
            for stream_idx, stream_len in enumerate(blens):
                if stream_len and stream_idx in col_raw:
                    col_raw[stream_idx].extend(memoryview(pkt_buf)[cursor : cursor + stream_len])
                cursor += stream_len
        elif ptype not in (PACKET_INDEX, PACKET_IGNORED):
            raise ValueError(f"scan {scan.index}: unknown E57 packet type {ptype}")

        pkt_pos += plen
        ready = ready_count()
        while ready >= chunk_size or (ready > 0 and records_yielded + ready >= total_records):
            take = min(chunk_size, ready)
            yield emit_batch(take)
            records_yielded += take
            ready -= take

    tail_ready = ready_count()
    while tail_ready > 0:
        take = min(chunk_size, tail_ready)
        yield emit_batch(take)
        records_yielded += take
        tail_ready -= take

    if records_yielded < total_records and not allow_truncated:
        raise ValueError(
            f"scan {scan.index}: decoded {records_yielded} of {total_records} records before EOF"
        )
