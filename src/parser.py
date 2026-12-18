from __future__ import annotations

import json
import re

from backend.schemas import ExtractionResult
from src.validators import detect_color, detect_quantity, detect_size, normalize_text


def parse_json_object(raw: str) -> dict:
    """Parse strict JSON, tolerating a common accidental Markdown fence."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response did not contain a JSON object")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def fake_extract(message: str, catalog: list[dict]) -> ExtractionResult:
    """Deterministic mock extractor used when no LLM credentials are configured."""
    text = normalize_text(message)
    intent = "unknown_or_handoff"
    text_clean = re.sub(r"\b(?:bo qua|xoa toan bo|xoa het|xoa tat ca|doi tra|hoan tra|chinh sach doi tra)\b", "", text)
    has_update_verb = any(re.search(rf"\b{re.escape(word)}\b", text_clean) for word in (
        "doi", "sua", "cap nhat", "thay", "bo", "xoa", "bot", "giam", "loai bo", "huy mon", "bo mon", "khong lay", "huy"
    )) and not any(p in text_clean for p in ("huy don", "khong mua nua", "thoi khong lay", "huy dat hang", "xoa draft"))
    has_update_target = any(re.search(rf"\b{re.escape(word)}\b", text_clean) for word in (
        "don", "dia chi", "noi nhan", "sdt", "so dien thoai", "ten nguoi nhan", "so luong", "nguoi nhan", "thanh", "sang",
        "ao", "ly", "coc", "tra", "ca phe", "tui", "sp", "san pham", "mat hang", "hang", "mau", "size", "mon", "cai", "hop",
        "tshirt", "mug", "coffee", "tea", "bag"
    ))
    is_update = (
        (has_update_verb and has_update_target)
        or any(phrase in text for phrase in ("giao sang", "chuyen sang", "nhan o"))
        or bool(re.search(r"(?:^|\s)(?:#|don\s*#?|ma\s*#?|id\s*#?)?[0-9a-f]{8}\b", text))
    )
    asks_price = any(phrase in text for phrase in ("gia bao nhieu", "bao nhieu tien", "gia the nao", "gia cua", "gia sao", "bn tien", "gia bn", "nhieu tien"))
    asks_stock = (
        any(word in text for word in ("con hang", "con mau", "ton kho", "het hang", "con size", "co hang", "con ko", "con k"))
        or ("con " in text and "khong" in text)
        or ("co " in text and "khong" in text)
        or any(w in text for w in ("con ao", "con ly", "con coc", "con tra", "con ca phe", "con tui", "con sp"))
        or "check ton" in text
        or (text.startswith("con ") and not any(w in text for w in ("chot", "mua", "dat")))
    )
    has_order_phrase = (
        any(word in text for word in ("chot", "mua", "dat hang", "lay ", "cho em", "cho chi", "cho minh", "toi muon mua", "order", "ship", "them", "cho them", "lay them", "bo sung", "cong them"))
        or any(re.search(rf"\b{w}\b", text) for w in ("dat", "chot", "mua", "order", "ship", "them"))
    )

    def sku_in_text(sku_code: str, t: str) -> bool:
        sc = sku_code.lower()
        if sc in t:
            return True
        if len(sc) >= 6 and sc.rstrip("g") in t:
            return True
        return False

    has_sku_code = any(p.get("sku") and sku_in_text(p["sku"], text) for p in catalog) or "sku" in text
    has_qty_order = "so luong" in text and any(re.search(rf"\b{re.escape(w)}\b", text) for w in ("ao", "ly", "coc", "tra", "ca phe", "tui", "sp", "san pham"))
    wants_order = has_order_phrase or has_sku_code or has_qty_order

    if is_update:
        intent = "update_order"
    elif asks_price:
        intent = "check_price"
    elif asks_stock:
        intent = "check_stock"
    elif wants_order:
        intent = "create_order"

    quantity = detect_quantity(message)
    color = detect_color(message)
    size = detect_size(message)

    # Pick descriptive wording only; actual SKU selection is performed against the DB.
    requested_product = None

    # Khớp trực tiếp mã SKU trước
    for product in catalog:
        if product.get("sku") and product["sku"].lower() in text:
            requested_product = product["name"]
            color = color or product.get("color")
            size = size or product.get("size")
            break

    if not requested_product:
        normalized_aliases: list[tuple[int, str]] = []
        for product in catalog:
            for alias in [product.get("name", ""), *product.get("aliases", [])]:
                alias_n = normalize_text(alias)
                if alias_n and re.search(rf"\b{re.escape(alias_n)}\b", text):
                    normalized_aliases.append((len(alias_n), alias))
        if normalized_aliases:
            requested_product = max(normalized_aliases, key=lambda pair: pair[0])[1]
        else:
            for token in ("ao", "ly", "coc", "ca phe", "tra", "tui"):
                if re.search(rf"\b{re.escape(token)}\b", text):
                    requested_product = token
                    break

    items = []
    if intent in {"create_order", "check_stock", "check_price"} and (requested_product or color or size):
        items = [{
            "requested_product": requested_product,
            "sku": None,
            "variant": {"color": color, "size": size},
            "quantity": quantity if intent == "create_order" else 1,
        }]

    phone_match = re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", message)
    phone = re.sub(r"[\s.-]", "", phone_match.group(0)) if phone_match else None
    name_match = re.search(r"(?:họ và tên|ho va ten|tên người nhận|người nhận|tên|ten nguoi nhan|nguoi nhan|ten)\s*[:：]?\s*([A-Za-zÀ-ỹ ]{2,80})", message, flags=re.IGNORECASE)
    customer_name = name_match.group(1).strip(" ,.;") if name_match else None
    if customer_name:
        customer_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|dc|đc)\s*[:：]?", customer_name, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")
    address_match = re.search(r"(?:giao về|giao ve|địa chỉ|dia chi|nơi nhận|noi nhan|nhận ở|nhan o)\s*(?:là|thành|sang|về)?\s*[:：]?\s*(.+)$", message, flags=re.IGNORECASE)
    address = address_match.group(1).strip(" ,.;") if address_match else None
    if address:
        for prep in ("ở ", "tại ", "là ", "o ", "tai ", "la "):
            if address.lower().startswith(prep):
                address = address[len(prep):].strip()
        address = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone)\s*[:：]?", address, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")

    missing: list[str] = []
    if intent == "create_order":
        if not customer_name:
            missing.append("recipient_name")
        if not phone:
            missing.append("phone_number")
        if not address or not any(ch.isdigit() for ch in address) or len(address) < 10:
            missing.append("full_delivery_address")

    update_qty = None
    if intent == "update_order":
        if any(w in text for w in ("doi thanh", "sua thanh", "thanh", "tang", "giam", "lay", "so luong", "cai", "ao", "ly", "hop")):
            update_qty = quantity

    result = {
        "intent": intent,
        "confidence": "medium" if intent != "unknown_or_handoff" else "low",
        "items": items,
        "customer": {"name": customer_name, "phone": phone, "address": address},
        "missing_information": missing,
        "requires_human_review": intent == "unknown_or_handoff",
        "evidence": [message[:220]],
        "update_quantity": update_qty,
    }
    return ExtractionResult.model_validate(result)
