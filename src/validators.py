from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from backend.schemas import ExtractionResult


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    # Normalize punctuation and informal negation slang before stripping accents so "hẻm/hỏng/hồng" stay intact.
    value = value.replace("·", " ").replace("•", " ").replace("|", " ").casefold()
    value = re.sub(r"\b(?:k|ko|khg|kh|hông|hok)\b", "không", value)
    value = unicodedata.normalize("NFD", value)
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("đ", "d")
    # Chuẩn hóa viết tắt tiếng Việt thường gặp trong chat live commerce
    value = re.sub(r"\b(?:sz)\b", "size", value)
    value = re.sub(r"\b(?:bn|bao nhiu|nhiu)\b", "bao nhieu", value)
    value = re.sub(r"\b(?:sp)\b", "san pham", value)
    return re.sub(r"\s+", " ", value).strip()


def parse_extraction(data: object) -> "ExtractionResult":
    """Validate a model/mock result before business code may use it."""
    from backend.schemas import ExtractionResult

    return ExtractionResult.model_validate(data)


_FALSE_COLOR_HOMOGRAPHS_RE = re.compile(
    r"\b(?:đến|đèn|đền|đồ|độ|đó|đỗ|đổ|đò|đô|đố|đơ|dơ|dở|bé|bè|bế|bể|bệ|bề|bẻ|bê|tràng|trạng|trăng)\b",
    flags=re.IGNORECASE,
)
_LOCATION_PREFIX_SIZE_RE = (
    r"(?<!\btoa\s)(?<!\bkhu\s)(?<!\blo\s)(?<!\bblock\s)(?<!\btang\s)(?<!\bphong\s)"
    r"(?<!\bday\s)(?<!\bnha\s)(?<!\bpho\s)(?<!\bhem\s)(?<!\bngo\s)(?<!\bduong\s)"
    r"(?<!\bphuong\s)(?<!\bxa\s)(?<!\bquan\s)(?<!\bhuyen\s)(?<!\btinh\s)"
)


_COLOR_CONTEXT_PREFIX = r"(?:mau|ao|thun|phong|basic|ly|coc|su|tui|tote|vai|canvas)"


def detect_color(message: str) -> str | None:
    raw = (message or "").casefold()
    # Mask accented homographs (e.g. "đến", "đổ", "bề", "đó", "bé") before stripping diacritics.
    cleaned = _FALSE_COLOR_HOMOGRAPHS_RE.sub(" ", raw)
    text = normalize_text(cleaned)
    if re.search(r"\b(?:xanh duong|xanh|blue)\b", text):
        return "xanh"
    if re.search(r"\b(?:den|black)\b", text):
        return "đen"
    if re.search(r"\b(?:trắng|white)\b", raw) or re.search(rf"\b{_COLOR_CONTEXT_PREFIX}\s+trang\b", text):
        return "trang"
    if re.search(r"\b(?:đỏ|red)\b", raw) or re.search(rf"\b{_COLOR_CONTEXT_PREFIX}\s+do\b", text):
        return "do"
    if re.search(r"\b(?:kem|cream)\b", text) or re.search(rf"\b{_COLOR_CONTEXT_PREFIX}\s+be\b", text) or re.search(r"\bbe\b(?!\s+(?:mat|ngang|vo|cao))", text):
        return "be"
    return None


def detect_size(message: str) -> str | None:
    text = normalize_text(message)
    match = re.search(r"\b(?:size|co|sz)\s*(xxl|xl|xs|s|m|l)\b", text)
    if not match:
        match = re.search(rf"{_LOCATION_PREFIX_SIZE_RE}(?<!\d\s)\b(xxl|xl|xs|s|m|l)\b", text)
    return match.group(1).upper() if match else None


def detect_quantity(message: str) -> int | None:
    text = normalize_text(message)
    patterns = [
        r"\b(?:chot|lay|mua|dat|them|doi thanh|thanh)\s+(?:so luong\s*|sl\s*)?(?:la|tam|khoang)?\s*[:：=]?\s*(\d{1,3})\b",
        r"\b(?:so luong|sl|qty|quantity)\s*(?:la|tam|khoang)?\s*[:：=]?\s*(\d{1,3})\b",
        r"\b(?:x|nhan)\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:cai|chiec|ao|hop|ly|coc|tui|goi|san pham|sp)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return value if 1 <= value <= 100 else None

    word_numbers = {
        "mot": 1,
        "hai": 2,
        "ba": 3,
        "bon": 4,
        "nam": 5,
        "sau": 6,
        "bay": 7,
        "tam": 8,
        "chin": 9,
        "muoi": 10,
    }
    word_match = re.search(
        r"\b(?:chot|lay|mua|dat|them|doi thanh|thanh)?\s*(mot|hai|ba|bon|nam|sau|bay|tam|chin|muoi)\s+(?:cai|chiec|ao|hop|ly|coc|tui|goi|san pham|sp)\b",
        text,
    )
    if word_match:
        return word_numbers.get(word_match.group(1))
    return None


def catalog_candidates(message: str, catalog: Iterable[dict]) -> list[dict]:
    """Return plausible variants; never select an arbitrary SKU when multiple remain."""
    text = normalize_text(message)

    # 1. Khớp trực tiếp mã SKU nếu có trong message (ví dụ: TSHIRT-BLK-M hoặc TEA-250)
    for item in catalog:
        sku = item.get("sku", "").lower()
        if sku and (sku in text or (len(sku) >= 6 and sku.rstrip("g") in text)):
            return [item]

    color = detect_color(message)
    size = detect_size(message)
    pack_match = re.search(r"\b(\d{2,4})\s*(g|kg|ml|l)\b", text)
    pack_size = (pack_match.group(1) + pack_match.group(2)) if pack_match else None
    category_terms = {
        "apparel": ("ao", "thun", "shirt"),
        "drinkware": ("ly", "coc", "mug"),
        "grocery": ("ca phe", "coffee", "tra", "tea"),
        "accessories": ("tui", "bag"),
    }
    candidates: list[tuple[dict, bool]] = []
    has_any_text_match = False
    for item in catalog:
        search_terms = [item.get("name", ""), item.get("sku", ""), *item.get("aliases", [])]
        category_match = any(
            re.search(rf"\b{re.escape(normalize_text(term))}\b", text)
            for term in category_terms.get(item.get("category", ""), ())
        )
        text_match = any(
            re.search(rf"\b{re.escape(normalize_text(term))}\b", text)
            for term in search_terms
            if normalize_text(term)
        )
        if not (text_match or category_match):
            continue
        if color and item.get("color") and normalize_text(item["color"]) != normalize_text(color):
            continue
        if color and item.get("color") is None and item.get("category") in ("apparel", "drinkware") and not text_match:
            continue
        if size and item.get("size") and normalize_text(item["size"]) != normalize_text(size):
            continue
        if size and item.get("size") is None and item.get("category") in ("apparel",) and not text_match:
            continue
        if pack_size and normalize_text(item.get("size")) != normalize_text(pack_size):
            continue
        if text_match:
            has_any_text_match = True
        candidates.append((item, text_match))

    # If any product had an explicit name/alias/SKU match, filter out category-only noise
    if has_any_text_match:
        candidates = [c for c in candidates if c[1]]

    unique = {item[0]["sku"]: item[0] for item in candidates}
    return list(unique.values())


def is_complete_address(value: str | None) -> bool:
    if not value:
        return False
    text = value.strip()
    norm = normalize_text(text)
    if norm.startswith(("quan ", "huyen ", "phuong ", "xa ", "tinh ", "thanh pho ")):
        return False
    has_street_or_building = any(ch.isdigit() for ch in text) or (
        len(text) >= 15
        and "," in text
        and any(w in norm for w in ("xa ", "phuong ", "thi tran ", "quan ", "huyen ", "toa ", "duong ", "ngo ", "thon ", "ap "))
    )
    return len(text) >= 10 and has_street_or_building
