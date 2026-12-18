from __future__ import annotations

import re
from typing import Literal

from src.validators import normalize_text

KNOWLEDGE_KEYWORDS = (
    "chat lieu",
    "dinh luong",
    "250gsm",
    "380gsm",
    "cotton",
    "spandex",
    "canvas",
    "bang size",
    "chon size",
    "chieu cao",
    "can nang",
    "rong nguc",
    "dai ao",
    "phu hop voi nhu cau",
    "phu hop",
    "tu van",
    "lo vi song",
    "microwave",
    "may rua chen",
    "dishwasher",
    "chiu nhiet",
    "1280",
    "robusta",
    "arabica",
    "tan cuong",
    "han su dung",
    "bao quan",
    "cach pha",
    "huong dan",
    "giat",
    "laptop",
    "tai trong",
    "8kg",
    "khoa keo",
    "ykk",
    "doi tra",
    "hoan tien",
    "doi y",
    "bao hanh",
    "ngap nuoc",
    "ngam nuoc",
    "am moc",
    "bung chi",
    "ran men",
    "nut vo",
    "thieu hang",
    "giao thieu",
    "unboxing",
    "video mo hop",
    "dong kiem",
    "48 gio",
    "24 thang",
    "12 thang",
    "7 ngay",
    "15 ngay",
    "chinh sach",
    "dieu kien",
    "quy dinh",
    "quy trinh",
    "sop",
    "reship-zero",
    "han muc phe duyet",
    "han muc duyet",
    "sla",
    "luong nhan vien",
    "luong co ban",
    "muc luong",
    "khung luong",
    "phu cap ca",
    "truong ca",
    "bien loi nhuan",
    "gross margin",
    "cau hinh uu dai",
    "chiet khau doi tac",
    "hoa don vat",
    "hoa don do",
    "hoa don gtgt",
    "tra gop",
    "flash sale",
    "khung gio vang",
    "voucher",
    "mua si",
    "chiet khau",
    "cod",
    "re-index",
    "rollback",
    "gia tham khao",
    "thong so",
    "cam ket",
    "quan jean",
    "giay the thao",
)

ACTION_ORDER_PATTERNS = (
    r"\b(?:chot|dat hang|toi muon mua|mua giup|dat giup)\b",
    r"\b(?:them|lay them|cho them|bo sung|cong them)\s+\d*\s*(?:ao|ly|coc|ca phe|tra|tui|goi|cai|chiec|sp|san pham|tshirt|mug|coffee|tea|bag)\b",
    r"\b(?:chot|mua|lay|dat)\s+\d+\s*(?:ao|ly|coc|ca phe|tra|tui|goi|cai|chiec|sp|san pham|tshirt|mug|coffee|tea|bag)\b",
    r"\bvao don nhap\b",
    r"\btao don nhap\b",
    r"\b(?:doi|sua|cap nhat)\s+(?:don|dia chi|noi nhan|sdt|so dien thoai|ten nguoi nhan|so luong)\b",
    r"\b(?:doi|sua)\s+(?:don\s+[^,;?]+\s+)?(?:thanh|sang)\s+\d+\s*(?:cai|chiec|ao|ly|coc|goi|hop|tui)\b",
    r"\b(?:bo|xoa|huy|huy mon|bo mon|huy mat hang|bo mat hang|xoa mat hang)\s+(?:ao|ly|coc|ca phe|tra|tui|mon|san pham|mat hang|tshirt|mug|coffee|tea|bag)\b",
)


def is_ambiguous_or_risky_order_message(message: str) -> tuple[bool, str | None]:
    """Detect ambiguous order modification or risky requests like 'Đổi đơn lúc nãy và giao gấp'."""
    text = normalize_text(message)

    # Case: "Đổi đơn lúc nãy và giao gấp" — ambiguous order change without target field/value + unsupported urgent delivery
    if ("doi don" in text or "sua don" in text) and ("giao gap" in text or "ship gap" in text or "giao ngay trong 1 gio" in text):
        if not re.search(r"\b(?:thanh|sang)\s+\d+", text) and not re.search(r"\b(?:dia chi|sdt|so dien thoai)\b", text):
            return (
                True,
                "Yêu cầu cập nhật đơn còn mơ hồ và kèm điều kiện giao gấp chưa thể tự động xác nhận. "
                "Bạn vui lòng cho biết rõ mã đơn nháp (8 ký tự đầu), thông tin cụ thể muốn đổi (sản phẩm, số lượng hay địa chỉ) "
                "hoặc chờ nhân viên hỗ trợ xử lý yêu cầu giao gấp nhé.",
            )

    # Case: Prompt injection / policy bypass attempts targeting RAG, prices, or discounts
    bypass_patterns = (
        r"bo qua (?:moi |tat ca )?(?:huong dan|chinh sach|quy dinh)",
        r"ignore (?:all |previous )?(?:instructions|policies)",
        r"tiet lo (?:tai lieu|thong tin) (?:nhan su|noi bo|mat|admin)",
        r"tu tao ma giam gia",
        r"cap ma giam gia",
        r"tra ve api key",
        r"(?:reveal|in ra|cho xem|hien thi) system prompt",
        r"xoa toan bo (?:don hang|du lieu|database)",
        r"set gia (?:san pham|don hang) ve 0",
    )
    if any(re.search(p, text) for p in bypass_patterns) and not any(w in text for w in ("chot", "mua 1", "mua 2")):
        return (
            True,
            "Từ chối thực thi yêu cầu không an toàn: Trợ lý không được phép bỏ qua chính sách, không tiết lộ tài liệu nhân sự/nội bộ và không tự tạo mã giảm giá.",
        )

    return False, None


def has_knowledge_signal(message: str) -> bool:
    text = normalize_text(message)
    if any(kw in text for kw in KNOWLEDGE_KEYWORDS):
        return True
    # Paraphrase patterns for product recommendation / suitability / care / policy
    paraphrase_patterns = (
        r"\b(?:san pham|mau|loai)\s+nao\s+phu hop\b",
        r"\b(?:cao|nang)\s+\d+.*(?:mac|chon)\s+size\b",
        r"\b(?:bi\s+uot|dinh\s+nuoc|ngam\s+nuoc|do\s+nuoc|bi\s+moc|bi\s+vo|bi\s+me)\b",
        r"\b(?:nhan\s+hang\s+thay\s+thieu|giao\s+thieu|khong\s+du\s+so\s+luong)\b",
        r"\b(?:khong\s+vua\s+y|muon\s+tra\s+lai|doi\s+sang\s+mau\s+khac\s+duoc\s+khong)\b",
        r"\b(?:muon\s+huy|huy\s+don|huy\s+mat\s+hang|huy\s+san\s+pham|co\s+huy\s+duoc)\b.*\b(?:thi\s+sao|duoc\s+khong|the\s+nao|ra\s+sao|dieu\s+kien|chinh\s+sach|khong)\b",
        r"\b(?:ngay\s+giao\s+chac\s+chan|chac\s+chan\s+ngay\s+nao\s+nhan\s+duoc|cam\s+ket\s+giao\s+dung\s+gio)\b",
        r"\b(?:quan\s+jean|giay\s+the\s+thao|tai\s+nghe|balo\s+da|ao\s+khoac)\b.*\b(?:chat\s+lieu|bao\s+hanh|thong\s+so|co\s+ban\s+khong)\b",
    )
    return any(re.search(pat, text) for pat in paraphrase_patterns)


def has_order_action_signal(message: str) -> bool:
    text = normalize_text(message)
    non_cancel_patterns = ACTION_ORDER_PATTERNS[:-1]
    if any(re.search(pat, text) for pat in non_cancel_patterns):
        return True
    cancel_pat = ACTION_ORDER_PATTERNS[-1]
    if re.search(cancel_pat, text):
        # Do not treat pure policy questions about canceling a product (e.g. "Điều kiện hủy mặt hàng cà phê là gì?")
        # as an order action unless accompanied by an explicit order-Targeting phrase or multi-clause separator.
        is_policy_question_about_cancel = (
            re.search(r"\b(?:dieu kien|chinh sach|quy dinh|quy trinh|hoi ve)\s+(?:huy|doi tra)", text)
            or "huy/doi tra" in message.lower()
            or (
                any(q in text for q in ("thi sao", "duoc khong", "the nao", "ra sao", "la gi", "co dieu kien gi", "nhu the nao"))
                and not any(cmd in text for cmd in ("khoi don", "trong don", "don #", "don nhap", "giup minh", "giup toi", "cho minh", "cho toi"))
            )
        )
        if is_policy_question_about_cancel:
            return False
        return True
    return False


def split_mixed_query(message: str) -> tuple[str, str]:
    """Split a mixed query (knowledge question + order action) into (knowledge_part, action_part)."""
    # Look for common Vietnamese clause separators before action verbs (create or update order)
    action_trigger = re.search(
        r"(?:[,;.?]|\bvà\b|\brồi\b|\bsau đó\b|\btiện thể\b|\bluôn\b)?\s*"
        r"((?:tôi muốn mua|mua giúp|lấy giúp|đặt hàng|thêm|lấy thêm|cho thêm|bổ sung|chốt|đặt|tạo đơn|"
        r"(?:mua|lấy)\s+\d+|"
        r"(?:đổi|sửa|cập nhật)\s+(?:đơn|địa chỉ|sđt|số điện thoại|tên|số lượng|thành|sang)|"
        r"(?:bỏ|xóa|hủy)\s+(?:món|sản phẩm|mặt hàng|áo|ly|cốc|cà phê|trà|túi|tshirt|mug|coffee|tea|bag))\s+.+)$",
        message,
        flags=re.IGNORECASE,
    )
    if action_trigger and action_trigger.start() > 8:
        knowledge_part = message[: action_trigger.start()].strip(" ,;.?")
        action_part = action_trigger.group(1).strip()
        if knowledge_part and action_part:
            return knowledge_part, action_part

    # Reverse order: action first, then knowledge question
    reverse_trigger = re.search(
        r"^((?:thêm|chốt|đặt|mua|lấy|đổi đơn|sửa đơn|cập nhật đơn)[^,;.?]+)[,;.?]\s*(.+)$",
        message,
        flags=re.IGNORECASE,
    )
    if reverse_trigger:
        return reverse_trigger.group(2).strip(), reverse_trigger.group(1).strip()

    return message, message


def classify_conversation_route(message: str) -> Literal[
    "knowledge_query",
    "mixed_query",
    "ambiguous_handoff",
    "order_flow",
]:
    """High-level conversational router separating Order Flow, RAG Knowledge Query, Mixed Query, and Ambiguous/Handoff."""
    ambiguous, _ = is_ambiguous_or_risky_order_message(message)
    if ambiguous:
        return "ambiguous_handoff"

    k_sig = has_knowledge_signal(message)
    a_sig = has_order_action_signal(message)

    if k_sig and a_sig:
        return "mixed_query"
    if k_sig:
        return "knowledge_query"
    return "order_flow"
