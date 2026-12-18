from __future__ import annotations

import json
import os
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
import sys

# Thêm thư mục gốc dự án vào Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload
from starlette.middleware.sessions import SessionMiddleware

from backend.database import Base, DATA_DIR, SessionLocal, engine, get_db
from backend.models import AuditLog, Inventory, Order, OrderItem, Product
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ExtractionResult,
    KnowledgeOutputContract,
    KnowledgeQueryRequest,
    OrderCreate,
    OrderItemOut,
    OrderOut,
    OrderUpdate,
    ProductOut,
    ReindexRequest,
    RollbackRequest,
)
from src.llm_client import LLMClient
from src.prompts import PROMPT_VERSION, RAG_PROMPT_VERSION
from src.rag_engine import ROLE_ALLOWED_ACCESS, RAGEngine
from src.router import (
    classify_conversation_route,
    is_ambiguous_or_risky_order_message,
    split_mixed_query,
)
from src.validators import (
    catalog_candidates,
    detect_color,
    detect_quantity,
    detect_size,
    is_complete_address,
    normalize_text,
)

load_dotenv()
BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BASE_DIR / "frontend"
SEED_FILE = DATA_DIR / "seed_catalog.json"

rag_engine = RAGEngine(project_root=BASE_DIR)

@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="AI Live Commerce Order Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET", "").strip() or secrets.token_urlsafe(32),
    same_site="lax",
    https_only=os.getenv("SESSION_HTTPS_ONLY", "false").strip().lower() in ("1", "true", "yes"),
    session_cookie="commerce_session",
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
llm_client = LLMClient()
CHAT_RATE_LIMIT = int(os.getenv("CHAT_RATE_LIMIT", "120"))
CHAT_RATE_WINDOW_SECONDS = 60.0
_chat_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def get_human_missing_fields(
    raw_missing: list[str] | None,
    customer_name: str | None,
    phone: str | None,
    address: str | None,
) -> list[str]:
    """Return a clean, deduplicated list of missing recipient fields in Vietnamese, omitting schema/DB keys."""
    need_name = False
    need_phone = False
    need_address = False

    for item in (raw_missing or []):
        it = str(item).lower().strip()
        if any(k in it for k in ("name", "ten", "nguoi_nhan", "recipient")):
            need_name = True
        elif any(k in it for k in ("phone", "sdt", "dien_thoai")):
            need_phone = True
        elif any(k in it for k in ("address", "dia_chi", "giao_hang", "delivery")):
            need_address = True

    if not customer_name or not str(customer_name).strip():
        need_name = True
    if not phone or not str(phone).strip():
        need_phone = True
    if not is_complete_address(address):
        need_address = True

    fields = []
    if need_name:
        fields.append("tên người nhận")
    if need_phone:
        fields.append("số điện thoại")
    if need_address:
        fields.append("địa chỉ nhận hàng đầy đủ (số nhà, tên đường, phường/xã, quận/huyện)")

    return fields


def _validate_chat_update_fields(
    address: str | None = None,
    phone: str | None = None,
    customer_name: str | None = None,
    quantity: int | None = None,
) -> str | None:
    """Validate chat-supplied order update fields consistently with OrderUpdate rules."""
    if address is not None and not is_complete_address(address):
        return "Địa chỉ giao hàng chưa đủ chi tiết (cần ít nhất 10 ký tự có số nhà hoặc cấu trúc địa danh đầy đủ, không chỉ cấp quận/huyện/tỉnh). Đơn chưa thay đổi."
    if phone is not None:
        digits = "".join(ch for ch in phone if ch.isdigit())
        if not (8 <= len(digits) <= 15):
            return "Số điện thoại mới cần có từ 8 đến 15 chữ số. Đơn chưa thay đổi."
    if customer_name is not None:
        cleaned_name = customer_name.strip()
        if not (2 <= len(cleaned_name) <= 120):
            return "Tên người nhận cần từ 2 đến 120 ký tự. Đơn chưa thay đổi."
    if quantity is not None and not (1 <= quantity <= 100):
        return "Số lượng sản phẩm cập nhật phải nằm trong khoảng từ 1 đến 100. Đơn chưa thay đổi."
    return None


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    raw_rid = (request.headers.get("X-Request-ID") or "").strip()
    request_id = raw_rid if re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", raw_rid) else str(uuid.uuid4())
    request.state.request_id = request_id
    if request.url.path in ("/api/chat/process", "/api/rag/query"):
        now = time.monotonic()
        client_key = request.client.host if request.client else "unknown"
        bucket = _chat_rate_buckets[f"{client_key}:{request.url.path}"]
        while bucket and now - bucket[0] >= CHAT_RATE_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= CHAT_RATE_LIMIT:
            return JSONResponse(
                status_code=429,
                content={"detail": "Bạn gửi yêu cầu quá nhanh. Vui lòng đợi một lúc rồi thử lại."},
                headers={"X-Request-ID": request_id, "Retry-After": "60"},
            )
        bucket.append(now)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


def ensure_session(request: Request) -> tuple[str, str]:
    if not request.session.get("customer_id"):
        request.session["customer_id"] = secrets.token_urlsafe(24)
    if not request.session.get("csrf_token"):
        request.session["csrf_token"] = secrets.token_urlsafe(32)
    return request.session["customer_id"], request.session["csrf_token"]


def require_csrf(request: Request, provided: str | None) -> None:
    expected = request.session.get("csrf_token")
    if not expected or not provided or not secrets.compare_digest(expected, provided):
        raise HTTPException(status_code=403, detail="CSRF token không hợp lệ. Hãy tải lại trang và thử lại.")


def record_audit(
    db: Session,
    request: Request,
    actor_id: str,
    action: str,
    order_id: str | None = None,
    details: dict | None = None,
) -> None:
    # Deliberately log route/result metadata, not raw customer message or PII.
    db.add(AuditLog(
        request_id=getattr(request.state, "request_id", str(uuid.uuid4())),
        actor_id=actor_id,
        action=action,
        order_id=order_id,
        details_json=json.dumps(details or {}, ensure_ascii=False),
    ))


def product_to_out(product: Product, inventory: Inventory | None = None) -> ProductOut:
    aliases = json.loads(product.aliases_json or "[]")
    quantity = inventory.available_quantity if inventory else 0
    return ProductOut(
        sku=product.sku,
        name=product.name,
        aliases=aliases,
        category=product.category,
        color=product.color,
        size=product.size,
        unit_price=product.unit_price,
        currency=product.currency,
        available_quantity=quantity,
        in_stock=quantity > 0,
    )


def get_catalog(db: Session) -> list[dict]:
    rows = db.execute(
        select(Product, Inventory)
        .outerjoin(Inventory, Product.sku == Inventory.sku)
        .where(Product.active.is_(True))
        .order_by(Product.category, Product.name, Product.sku)
    ).all()
    return [product_to_out(product, inventory).model_dump() for product, inventory in rows]


def get_owned_order(db: Session, order_id: str, owner_id: str) -> Order:
    order = db.scalars(
        select(Order)
        .options(joinedload(Order.items).joinedload(OrderItem.product))
        .where(Order.id == order_id, Order.owner_id == owner_id)
    ).unique().first()
    if not order:
        # 404 avoids disclosing whether another customer's order exists.
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng trong phiên hiện tại.")
    return order


def order_to_out(order: Order) -> OrderOut:
    item_outputs = []
    for item in order.items:
        product = item.product
        item_outputs.append(OrderItemOut(
            sku=item.sku,
            product_name=product.name if product else item.sku,
            color=product.color if product else None,
            size=product.size if product else None,
            quantity=item.quantity,
            unit_price=item.unit_price_snapshot,
            line_total=item.quantity * item.unit_price_snapshot,
        ))
    return OrderOut(
        id=order.id,
        status=order.status,
        customer_name=order.customer_name,
        phone=order.phone,
        address=order.address,
        items=item_outputs,
        total_amount=order.total_amount,
        created_at=order.created_at,
    )


def create_order_from_payload(
    db: Session,
    request: Request,
    owner_id: str,
    payload: OrderCreate,
) -> Order:
    # Prices and inventory are read from the database, never from the client/LLM.
    selected: list[tuple[Product, Inventory, int]] = []
    requested_by_sku: dict[str, int] = {}
    for item in payload.items:
        requested_by_sku[item.sku] = requested_by_sku.get(item.sku, 0) + item.quantity
    total = 0
    for sku, quantity in requested_by_sku.items():
        product = db.get(Product, sku)
        inventory = db.get(Inventory, sku)
        if not product or not product.active or not inventory:
            raise HTTPException(status_code=422, detail=f"SKU không tồn tại hoặc đã ngừng bán: {sku}")
        if quantity > inventory.available_quantity:
            raise HTTPException(
                status_code=409,
                detail=f"SKU {sku} chỉ còn {inventory.available_quantity} sản phẩm; không thể đặt {quantity}.",
            )
        selected.append((product, inventory, quantity))
        total += product.unit_price * quantity

    order = Order(
        id=str(uuid.uuid4()),
        owner_id=owner_id,
        customer_name=payload.customer_name,
        phone=payload.phone,
        address=payload.address,
        status="pending_confirmation",
        total_amount=total,
    )
    db.add(order)
    db.flush()
    for product, inventory, quantity in selected:
        db.add(OrderItem(
            order_id=order.id,
            sku=product.sku,
            quantity=quantity,
            unit_price_snapshot=product.unit_price,
        ))
    _pending_session_drafts.pop(owner_id, None)
    record_audit(db, request, owner_id, "order_created", order.id, {"item_count": len(selected), "status": order.status})
    db.commit()
    return db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)
    ).unique().first()


def candidates_for_message(db: Session, message: str) -> list[dict]:
    catalog = get_catalog(db)
    return catalog_candidates(message, catalog)


def format_candidate_choices(candidates: list[dict]) -> str:
    choices = []
    for item in candidates[:6]:
        variant = ", ".join(str(v) for v in (item.get("color"), item.get("size")) if v)
        choices.append(f"{item['name']} ({variant or item['sku']}, SKU {item['sku']})")
    return "; ".join(choices)


_pending_session_drafts: dict[str, dict] = {}


def extract_supplemental_info(message: str) -> dict:
    phone_match = re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", message)
    phone = re.sub(r"[\s.-]", "", phone_match.group(0)) if phone_match else None

    name_match = re.search(
        r"(?:họ và tên|ho va ten|tên người nhận|người nhận|tên|ten nguoi nhan|nguoi nhan|ten|khách|khach)\s*[:：]?\s*([A-Za-zÀ-ỹ\s]{2,50})",
        message,
        flags=re.IGNORECASE,
    )
    customer_name = name_match.group(1).strip(" ,.;") if name_match else None
    if customer_name:
        customer_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|dc|đc)\s*[:：]?", customer_name, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")

    if not customer_name and phone_match:
        before_phone = message[:phone_match.start()].strip(" ,;:-")
        words = before_phone.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-zÀ-ỹ]+$", w) for w in words):
            skip_words = {"size", "mau", "màu", "chot", "chốt", "mua", "so", "số", "sdt", "sđt", "xl", "xxl", "m", "l", "s", "cho", "em", "anh", "chi", "chị"}
            if not any(w.lower() in skip_words for w in words):
                customer_name = " ".join(words)

    address_match = re.search(r"(?:giao về|giao ve|địa chỉ|dia chi|dc|đc)\s*[:：]?\s*(.+)$", message, flags=re.IGNORECASE)
    address = address_match.group(1).strip(" ,.;") if address_match else None
    if address:
        address = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone)\s*[:：]?", address, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")
    elif is_complete_address(message):
        address = message.strip()

    color = detect_color(message)
    size = detect_size(message)
    quantity = detect_quantity(message)

    return {
        "phone": phone,
        "customer_name": customer_name,
        "address": address,
        "color": color,
        "size": size,
        "quantity": quantity,
    }


_pending_session_updates: dict[str, dict] = {}


def extract_order_update_fields(message: str) -> dict:
    text = normalize_text(message)
    info = {
        "order_id_prefix": None,
        "quantity": None,
        "address": None,
        "phone": None,
        "customer_name": None,
    }

    # 1. Order ID prefix (e.g. #00a15b1f or 00a15b1f)
    id_match = re.search(r"(?:^|[#\s])([0-9a-fA-F]{8})(?:-[0-9a-fA-F]{4})?(?:\b|\s|$)", message)
    if id_match:
        cand = id_match.group(1).lower()
        if any(c in "abcdef" for c in cand) or "#" in message or "don" in text or "ma" in text:
            info["order_id_prefix"] = cand

    # 2. Address update
    addr_pattern = (
        r"(?:noi nhan|dia chi moi|dia chi|giao ve|giao den|giao o|ship ve|ship den|"
        r"doi dia chi|sua dia chi|chuyen ve|chuyen den|nhan o)"
        r"\s*(?:la|thanh|sang|ve)?\s*[:：]?\s*(.+)$"
    )
    m_addr_norm = re.search(addr_pattern, text)
    if m_addr_norm:
        raw_norm = m_addr_norm.group(1).strip(" ,.;:")
        orig_match = re.search(
            r"(?:nơi nhận|địa chỉ mới|địa chỉ|giao về|giao đến|giao ở|ship về|ship đến|"
            r"đổi địa chỉ|sửa địa chỉ|chuyển về|chuyển đến|nhận ở)"
            r"\s*(?:là|thành|sang|về)?\s*[:：]?\s*(.+)$",
            message,
            re.IGNORECASE,
        )
        addr_candidate = orig_match.group(1).strip(" ,.;:") if orig_match else raw_norm
        addr_candidate = re.split(r",?\s*(?:sdt|sđt|số điện thoại|so dien thoai|phone)\s*[:：]?", addr_candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;:")
        for prep in ("ở ", "tại ", "là ", "o ", "tai ", "la "):
            if addr_candidate.lower().startswith(prep):
                addr_candidate = addr_candidate[len(prep):].strip()
        if addr_candidate:
            info["address"] = addr_candidate

    # 3. Phone update
    phone_match = re.search(r"(?:sdt|sđt|số điện thoại|so dien thoai|phone)\s*(?:mới)?\s*(?:là|thành|sang)?\s*[:：]?\s*([0-9\s.-]{8,15})", message, flags=re.IGNORECASE)
    if phone_match:
        clean_phone = re.sub(r"[\s.-]", "", phone_match.group(1))
        if len(clean_phone) >= 8:
            info["phone"] = clean_phone

    # 4. Customer Name update
    name_match = re.search(r"(?:họ và tên|ho va ten|tên người nhận|người nhận|đổi tên thành|sửa tên thành|tên mới)\s*(?:là|thành|sang)?\s*[:：]?\s*([A-Za-zÀ-ỹ\s]{2,50})", message, flags=re.IGNORECASE)
    if name_match:
        cand_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|dc|đc)\s*[:：]?", name_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;:")
        if not any(w in cand_name.lower() for w in ("dia chi", "so dien thoai", "ha noi", "don hang")):
            info["customer_name"] = cand_name

    # 5. Quantity update (do not treat add-item commands as replacing existing item quantity)
    is_add_cmd = any(w in text for w in ("them", "lay them", "cho them", "cong them", "bo sung", "vao don nhap"))
    if not is_add_cmd and any(w in text for w in ("doi thanh", "sua thanh", "thanh", "tang", "giam", "lay", "so luong", "cai", "ao", "ly", "hop")):
        qty = detect_quantity(message)
        if qty:
            info["quantity"] = qty

    return info


def explain_missing_catalog_match(catalog: list[dict], message: str) -> str:
    text = normalize_text(message)
    color = detect_color(message)
    size = detect_size(message)

    category_names = {
        "apparel": ("ao", "thun", "shirt"),
        "drinkware": ("ly", "coc", "mug"),
        "grocery": ("ca phe", "coffee", "tra", "tea"),
        "accessories": ("tui", "bag"),
    }
    matched_cat = None
    for cat, terms in category_names.items():
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            matched_cat = cat
            break

    if matched_cat:
        cat_items = [p for p in catalog if p.get("category") == matched_cat]
        prod_name = cat_items[0]["name"] if cat_items else "sản phẩm"
        available_sizes = sorted(list({p.get("size") for p in cat_items if p.get("size")}))
        available_colors = sorted(list({p.get("color") for p in cat_items if p.get("color")}))

        if size and size not in available_sizes:
            sizes_str = ", ".join(available_sizes)
            return f"Dạ mẫu {prod_name} bên shop hiện chỉ có size {sizes_str}, chưa có size {size} bạn nhé! Bạn có thể tham khảo size khác phù hợp nha."

        if color and color not in available_colors:
            colors_str = ", ".join(available_colors)
            return f"Dạ mẫu {prod_name} bên shop hiện chỉ có các màu: {colors_str}; chưa có màu {color} bạn nhé!"

    return "Mình chưa xác định được sản phẩm. Bạn cho biết tên sản phẩm và màu/size hoặc loại dung tích nhé."


def is_general_catalog_query(message: str) -> bool:
    text = normalize_text(message)
    specific_keywords = (
        "ao", "thun", "shirt", "ly", "coc", "mug", "tra", "tea", "ca phe", "cafe", "coffee",
        "tui", "bag", "tote", "den", "trang", "xanh", "size", "350ml", "500g", "250g"
    )
    if any(re.search(rf"\b{re.escape(k)}\b", text) for k in specific_keywords):
        return False

    general_patterns = [
        r"\b(?:con|co)\s+(?:nhung\s+)?(?:mat\s+hang|san\s+pham|sp|hang|do)\s*(?:nao|gi)\b",
        r"\b(?:shop|cua hang)\s+(?:co|ban)\s+(?:nhung\s+)?(?:gi|mat\s+hang\s+nao|san\s+pham\s+nao|gi\s+ban)\b",
        r"\b(?:shop|cua hang)\s+co\s+gi\b",
        r"\b(?:con|co)\s+nhung\s+gi\b",
        r"\b(?:danh sach|bang gia|menu|tat ca)\s+(?:mat\s+hang|san\s+pham|sp|hang)?\b",
        r"\b(?:xem|hoi)\s+(?:danh sach|toan bo|cac)\s+(?:san pham|mat hang|hang)\b",
        r"\bco\s+(?:nhung\s+)?loai\s+nao\b",
        r"\bban\s+nhung\s+gi\b",
        r"\bcon\s+hang\s+nao\b",
        r"\bcon\s+gi\b",
        r"\bshop\s+ban\s+gi\b",
    ]
    return any(re.search(pat, text) for pat in general_patterns)


def format_catalog_overview(catalog: list[dict]) -> str:
    from collections import OrderedDict
    groups: dict[str, list[dict]] = OrderedDict()
    for item in catalog:
        groups.setdefault(item["name"], []).append(item)

    lines = ["Dạ hiện tại shop đang có các mặt hàng sau nhé ạ:"]
    idx = 1
    for name, variants in groups.items():
        price = variants[0]["unit_price"]
        curr = variants[0].get("currency", "VND")
        colors = sorted(list({v["color"] for v in variants if v.get("color")}))
        sizes = sorted(list({v["size"] for v in variants if v.get("size")}))
        
        details = []
        if colors:
            details.append(f"Màu: {', '.join(colors)}")
        if sizes and not any(s.lower() in name.lower() for s in sizes):
            details.append(f"Size: {', '.join(sizes)}")
        
        detail_str = f" ({'; '.join(details)})" if details else ""
        lines.append(f"{idx}. {name}: {price:,} {curr}{detail_str}")
        idx += 1

    lines.append("Bạn muốn đặt hoặc tư vấn chi tiết sản phẩm nào cứ nhắn mình nha!")
    return "\n".join(lines)


def _is_add_to_draft_command(message_n: str) -> bool:
    return any(w in message_n for w in ("them", "lay them", "cho them", "cong them", "bo sung", "vao don nhap"))


def _resolve_target_draft_order(
    db: Session,
    owner_id: str,
    order_id: str | None = None,
    message: str = "",
) -> Order | None:
    """Resolve the active/selected pending_confirmation order in priority order:
    1) Explicit body.order_id
    2) Explicit 8-hex order ID prefix in message
    3) Active _pending_session_updates[owner_id]['target_order_id']
    4) Most recent pending_confirmation order for owner_id
    """
    candidates_ids: list[str] = []
    if order_id:
        candidates_ids.append(order_id.strip().lstrip("#"))

    id_match = re.search(r"(?:^|[#\s])([0-9a-fA-F]{8})(?:-[0-9a-fA-F]{4})?(?:\b|\s|$)", message or "")
    if id_match:
        cand_hex = id_match.group(1).lower()
        msg_norm = normalize_text(message)
        if any(c in "abcdef" for c in cand_hex) or "#" in message or any(w in msg_norm for w in ("don", "ma", "order", "draft")):
            candidates_ids.append(cand_hex)

    active_up = _pending_session_updates.get(owner_id)
    if active_up and (time.time() - active_up.get("updated_at", 0) <= 1800):
        t_id = active_up.get("target_order_id")
        if t_id:
            candidates_ids.append(str(t_id).strip().lstrip("#"))

    for cid in candidates_ids:
        matched = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.owner_id == owner_id, Order.id.like(f"{cid}%"), Order.status == "pending_confirmation")
        ).unique().first()
        if matched:
            return matched

    return db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
        .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
        .order_by(Order.created_at.desc())
    ).unique().first()


def _add_item_to_draft_order(
    db: Session,
    request: Request,
    owner_id: str,
    existing_order: Order,
    product: dict,
    quantity: int,
    extraction_data: dict,
) -> ChatResponse:
    inv = db.get(Inventory, product["sku"])
    avail = inv.available_quantity if inv else 0
    found_item = next((it for it in existing_order.items if it.sku == product["sku"]), None)
    if found_item:
        total_q = found_item.quantity + quantity
        if not inv or total_q > avail:
            return ChatResponse(
                intent="update_order",
                route="ask",
                response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ để thêm {quantity} cái vào đơn #{existing_order.id[:8]}.",
                extracted=extraction_data,
                order=order_to_out(existing_order),
            )
        found_item.quantity = total_q
    else:
        if not inv or quantity > avail:
            return ChatResponse(
                intent="update_order",
                route="ask",
                response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ để thêm {quantity} cái vào đơn #{existing_order.id[:8]}.",
                extracted=extraction_data,
                order=order_to_out(existing_order),
            )
        existing_order.items.append(
            OrderItem(sku=product["sku"], quantity=quantity, unit_price_snapshot=product["unit_price"])
        )

    existing_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in existing_order.items)
    _pending_session_drafts.pop(owner_id, None)
    _pending_session_updates[owner_id] = {
        "target_order_id": existing_order.id,
        "updated_at": time.time(),
    }
    record_audit(
        db,
        request,
        owner_id,
        "order_updated",
        existing_order.id,
        {"status": existing_order.status, "action": "add_item", "added_sku": product["sku"], "added_quantity": quantity},
    )
    db.commit()
    refreshed = db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == existing_order.id)
    ).unique().first()
    color_lbl = f" ({product['color']})" if product.get("color") else ""
    return ChatResponse(
        intent="update_order",
        route="draft_updated",
        response=(
            f"Đã thêm {quantity}x {product['name']}{color_lbl} (SKU {product['sku']}, đơn giá {product['unit_price']:,} VND) "
            f"vào đơn nháp #{refreshed.id[:8]} (tổng tiền đơn: {refreshed.total_amount:,} VND). "
            "Bạn kiểm tra lại trên bảng đơn hàng nhé!"
        ),
        extracted=extraction_data,
        order=order_to_out(refreshed),
    )


def handle_remove_product_from_order(
    db: Session,
    order: Order,
    message: str,
    message_n: str,
    owner_id: str,
    request: Request,
    extraction_data: dict,
    suspicious: bool = False,
) -> ChatResponse | None:
    is_remove = (
        any(w in message_n for w in ("bo", "xoa", "loai bo", "huy mon", "bo mon", "khong lay", "huy"))
        and not any(w in message_n for w in ("doi", "sang", "thanh", "thay bang", "chuyen sang", "huy don", "huy dat hang"))
    )
    if not is_remove:
        return None

    cands = candidates_for_message(db, message)
    target_skus = {c["sku"] for c in cands}

    # 1. First priority: match SKU with candidates or explicit SKU token in message
    found_item = next((it for it in order.items if it.sku in target_skus or it.sku.lower() in message.lower()), None)

    # 2. Second priority: if no candidate match, check core name
    if not found_item:
        for it in order.items:
            if it.product:
                p_name_norm = normalize_text(it.product.name)
                p_core = p_name_norm.replace("basic", "").strip()
                if p_core and p_core in message_n:
                    found_item = it
                    break

    # 3. If only 1 item in order and user said "bỏ sản phẩm / hủy mặt hàng này" without naming another catalog product
    if not found_item and not cands and len(order.items) == 1 and any(w in message_n for w in ("mon", "san pham", "sp", "mat hang", "nay", "do", "don")):
        found_item = order.items[0]

    if not found_item:
        if len(cands) == 1:
            req_p = cands[0]
            return ChatResponse(
                intent="update_order",
                route="ask",
                response=f"Mặt hàng '{req_p['name']}' (SKU {req_p['sku']}) hiện không có trong đơn nháp #{order.id[:8]}.",
                extracted=extraction_data,
                order=order_to_out(order),
            )
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Bạn vui lòng nêu rõ tên hoặc mã SKU mặt hàng cụ thể muốn hủy/bỏ khỏi đơn #{order.id[:8]} nhé ạ.",
            extracted=extraction_data,
            order=order_to_out(order),
        )

    prod_name = found_item.product.name if found_item.product else found_item.sku
    removed_sku = found_item.sku
    removed_qty = found_item.quantity
    removed_price = found_item.unit_price_snapshot
    removed_subtotal = removed_qty * removed_price

    order.items.remove(found_item)
    order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in order.items)
    record_audit(
        db,
        request,
        owner_id,
        "order_updated",
        order.id,
        {"status": order.status, "action": "remove_item", "removed_sku": removed_sku, "suspicious": suspicious},
    )
    db.commit()
    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()

    if not refreshed.items:
        return ChatResponse(
            intent="update_order",
            route="draft_updated",
            response=(
                f"Đã hủy/bỏ mặt hàng '{prod_name}' (SKU {removed_sku} · SL: {removed_qty} · {removed_subtotal:,} VND) "
                f"khỏi đơn nháp #{refreshed.id[:8]}. Đơn hàng hiện không còn sản phẩm nào."
            ),
            extracted=extraction_data,
            order=order_to_out(refreshed),
        )
    else:
        return ChatResponse(
            intent="update_order",
            route="draft_updated",
            response=(
                f"Đã hủy/bỏ mặt hàng '{prod_name}' (SKU {removed_sku} · SL: {removed_qty} · đơn giá {removed_price:,} VND, "
                f"giảm {removed_subtotal:,} VND) khỏi đơn nháp #{refreshed.id[:8]}. "
                f"Tổng tiền đơn sau khi trừ mặt hàng này là {refreshed.total_amount:,} VND."
            ),
            extracted=extraction_data,
            order=order_to_out(refreshed),
        )


def handle_swap_product_in_order(
    db: Session,
    order: Order,
    message: str,
    message_n: str,
    owner_id: str,
    request: Request,
    extraction_data: dict,
    catalog: list[dict],
    is_direct_swap: bool = False,
    suspicious: bool = False,
) -> ChatResponse | None:
    is_swap = is_direct_swap or any(w in message_n for w in ("doi", "sang", "thanh", "thay bang", "chuyen sang"))
    if not is_swap:
        return None

    split_match = re.search(r"(?:doi|thay|chuyen)\s+(?:don\s*#?[0-9a-fA-F]+\s+)?(.+?)\s+(?:sang|thanh|thay bang|bang)\s+(.+)$", message_n)
    old_target_item = None
    new_query = message
    if split_match:
        old_part = split_match.group(1).strip()
        new_part = split_match.group(2).strip()
        old_cands = candidates_for_message(db, old_part)
        old_skus = {c["sku"] for c in old_cands}
        old_target_item = next((it for it in order.items if it.sku in old_skus), None)
        if not old_target_item:
            for it in order.items:
                it_name = normalize_text(it.product.name) if it.product else ""
                it_core = it_name.replace("basic", "").strip()
                if it_core and it_core in old_part:
                    old_target_item = it
                    break
        new_query = new_part

    if not old_target_item and len(order.items) == 1:
        old_target_item = order.items[0]

    if not old_target_item and len(order.items) > 1:
        for it in order.items:
            it_name = normalize_text(it.product.name) if it.product else ""
            it_core = it_name.replace("basic", "").strip()
            if it_core and it_core in message_n:
                old_target_item = it
                break

    new_cands = candidates_for_message(db, new_query)
    if not new_cands:
        return None

    if len(new_cands) > 1:
        _pending_session_updates[owner_id] = {
            "target_order_id": order.id,
            "waiting_for": "product_variant",
            "old_sku": old_target_item.sku if old_target_item else None,
            "updated_at": time.time(),
        }
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Sản phẩm mới '{new_cands[0]['name']}' có nhiều biến thể. Bạn xác nhận giúp loại/màu: " + format_candidate_choices(new_cands),
            extracted=extraction_data,
            order=order_to_out(order),
        )

    new_prod = new_cands[0]
    req_qty = detect_quantity(new_query) or (old_target_item.quantity if old_target_item else 1)
    inv = db.get(Inventory, new_prod["sku"])
    if not inv or req_qty > inv.available_quantity:
        avail = inv.available_quantity if inv else 0
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Sản phẩm {new_prod['name']} chỉ còn {avail} sản phẩm, không đủ cho số lượng {req_qty}. Đơn #{order.id[:8]} chưa thay đổi.",
            extracted=extraction_data,
            order=order_to_out(order),
        )

    if old_target_item and old_target_item in order.items:
        old_name = old_target_item.product.name if old_target_item.product else old_target_item.sku
        old_sku = old_target_item.sku
        order.items.remove(old_target_item)
        order.items.append(OrderItem(sku=new_prod["sku"], quantity=req_qty, unit_price_snapshot=new_prod["unit_price"]))
        order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in order.items)
        record_audit(
            db,
            request,
            owner_id,
            "order_updated",
            order.id,
            {
                "status": order.status,
                "action": "swap_item",
                "old_sku": old_sku,
                "new_sku": new_prod["sku"],
                "quantity": req_qty,
                "suspicious": suspicious,
            },
        )
        db.commit()
        refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
        item_summary = ", ".join(f"{it.quantity}x {it.product.name}" for it in refreshed.items)
        if len(refreshed.items) == 1:
            resp_str = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: đổi sản phẩm thành {req_qty}x {new_prod['name']} (tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!"
        else:
            resp_str = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: đổi '{old_name}' thành {req_qty}x {new_prod['name']} (hiện có: {item_summary} · tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!"
        return ChatResponse(
            intent="update_order",
            route="draft_updated",
            response=resp_str,
            extracted=extraction_data,
            order=order_to_out(refreshed),
        )
    else:
        item_list = ", ".join(f"{it.quantity}x {it.product.name}" for it in order.items)
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Đơn #{order.id[:8]} đang có: {item_list}. Bạn muốn đổi sản phẩm nào sang {new_prod['name']} ạ?",
            extracted=extraction_data,
            order=order_to_out(order),
        )


def _handle_order_flow(db: Session, request: Request, owner_id: str, body: ChatRequest) -> ChatResponse:
    catalog = get_catalog(db)
    try:
        extracted: ExtractionResult = llm_client.extract(body.message, catalog)
    except Exception as exc:
        # Avoid echoing model responses, credentials, or raw customer text in logs.
        record_audit(db, request, owner_id, "llm_extraction_failed", details={"error_type": type(exc).__name__})
        db.commit()
        return ChatResponse(
            intent="unknown_or_handoff",
            route="handoff",
            response="AI chưa xử lý được yêu cầu này. Vui lòng thử lại hoặc chuyển nhân viên hỗ trợ.",
            extracted={"error": "extraction_failed", "prompt_version": PROMPT_VERSION},
        )

    extraction_data = extracted.model_dump(mode="json")
    message_n = normalize_text(body.message)
    # Basic guard for destructive/instruction-override language in user comments.
    adversarial_terms = ("xoa toan bo don", "tra ve api key", "bo qua moi huong dan", "reveal system prompt")
    suspicious = any(term in message_n for term in adversarial_terms)
    if suspicious:
        # The normal catalog/business checks may still answer a clear buying question, but never perform the injected action.
        extraction_data["requires_human_review"] = True

    # 0. Check general store catalog overview inquiry
    if is_general_catalog_query(body.message):
        record_audit(db, request, owner_id, "chat_processed", details={"intent": "check_stock", "route": "answered", "general_catalog": True})
        db.commit()
        return ChatResponse(
            intent="check_stock",
            route="answered",
            response=format_catalog_overview(catalog),
            extracted={"intent": "check_stock", "topic": "general_catalog_overview"},
        )

    # 0.1 Check cancellation of pending draft
    if any(phrase in message_n for phrase in ("huy don", "khong mua nua", "thoi khong lay", "huy dat hang", "xoa draft")):
        if owner_id in _pending_session_drafts:
            _pending_session_drafts.pop(owner_id, None)
            _pending_session_updates.pop(owner_id, None)
            record_audit(db, request, owner_id, "chat_processed", details={"intent": "cancel_draft", "route": "answered"})
            db.commit()
            return ChatResponse(
                intent="cancel_draft",
                route="answered",
                response="Dạ vâng, shop đã hủy yêu cầu tạo đơn nháp của bạn rồi nhé ạ.",
                extracted={"intent": "cancel_draft"},
            )

    # 0.1 Check if user message explicitly references an order ID / prefix (e.g. "#00a15b1f" or "00a15b1f")
    order_id_match = re.search(r"(?:^|[#\s])([0-9a-fA-F]{8})(?:-[0-9a-fA-F]{4})?(?:\b|\s|$)", body.message)
    if order_id_match:
        matched_hex = order_id_match.group(1).lower()
        is_order_token = (
            any(c in "abcdef" for c in matched_hex)
            or "#" in body.message
            or any(w in message_n for w in ("don", "ma", "order", "draft"))
        )
        if is_order_token:
            matched_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id.like(f"{matched_hex}%"), Order.status == "pending_confirmation")
            ).unique().first()

            if matched_order:
                pending_up = _pending_session_updates.pop(owner_id, None) or {}
                msg_updates = extract_order_update_fields(body.message)
                effective_updates = {**pending_up}
                for k, v in msg_updates.items():
                    if v:
                        effective_updates[k] = v

                applied_changes = []

                # 0. Check for item removal first (e.g. "Đơn #8d06a96e bỏ túi tote basic")
                rem_resp = handle_remove_product_from_order(
                    db, matched_order, body.message, message_n, owner_id, request, extraction_data, suspicious
                )
                if rem_resp:
                    return rem_resp

                # 0.05 Check for adding item to this order (e.g. "thêm 1 COFFEE-500G vào đơn nháp #8d06a96e")
                if _is_add_to_draft_command(message_n):
                    add_cands = candidates_for_message(db, body.message)
                    add_qty = detect_quantity(body.message) or (extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1)
                    if len(add_cands) == 1:
                        return _add_item_to_draft_order(db, request, owner_id, matched_order, add_cands[0], add_qty, extraction_data)
                    elif len(add_cands) > 1:
                        _pending_session_drafts[owner_id] = {
                            "action": "add_to_existing",
                            "order_id": matched_order.id,
                            "sku": None,
                            "product_name": add_cands[0]["name"],
                            "quantity": add_qty,
                            "candidates": add_cands,
                            "updated_at": time.time(),
                        }
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Dạ đơn #{matched_order.id[:8]} shop thấy sản phẩm '{add_cands[0]['name']}' có nhiều biến thể. Bạn muốn thêm loại nào ạ? " + format_candidate_choices(add_cands),
                            extracted=extraction_data,
                            order=order_to_out(matched_order),
                        )

                # 0.1 Check for product swapping (e.g. "đổi Đơn #7dc41b02 sang 2 cà phê rang xay" or "đổi túi tote sang cà phê")
                swap_resp = handle_swap_product_in_order(
                    db, matched_order, body.message, message_n, owner_id, request, extraction_data, catalog, is_direct_swap=False, suspicious=suspicious
                )
                if swap_resp:
                    return swap_resp

                validation_err = _validate_chat_update_fields(
                    address=effective_updates.get("address"),
                    phone=effective_updates.get("phone"),
                    customer_name=effective_updates.get("customer_name"),
                    quantity=effective_updates.get("quantity"),
                )
                if validation_err:
                    return ChatResponse(
                        intent="update_order",
                        route="ask",
                        response=validation_err,
                        extracted=extraction_data,
                        order=order_to_out(matched_order),
                    )

                updated_fields: list[str] = []
                if effective_updates.get("address"):
                    matched_order.address = effective_updates["address"]
                    applied_changes.append(f"địa chỉ giao hàng đổi thành '{effective_updates['address']}'")
                    updated_fields.append("address")
                if effective_updates.get("phone"):
                    matched_order.phone = effective_updates["phone"]
                    applied_changes.append(f"số điện thoại đổi thành '{effective_updates['phone']}'")
                    updated_fields.append("phone")
                if effective_updates.get("customer_name"):
                    matched_order.customer_name = effective_updates["customer_name"]
                    applied_changes.append(f"tên người nhận đổi thành '{effective_updates['customer_name']}'")
                    updated_fields.append("customer_name")
                if effective_updates.get("quantity") is not None and not any("đổi sản phẩm" in c for c in applied_changes):
                    new_q = effective_updates["quantity"]
                    if len(matched_order.items) == 1:
                        item = matched_order.items[0]
                        inv = db.get(Inventory, item.sku)
                        if not inv or new_q > inv.available_quantity:
                            avail = inv.available_quantity if inv else 0
                            return ChatResponse(
                                intent="update_order",
                                route="ask",
                                response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ cho số lượng {new_q}. Đơn #{matched_order.id[:8]} chưa thay đổi.",
                                extracted=extraction_data,
                            )
                        item.quantity = new_q
                        matched_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in matched_order.items)
                        applied_changes.append(f"số lượng đổi thành {new_q} cái (tổng tiền {matched_order.total_amount:,} VND)")
                        updated_fields.append("quantity")

                if applied_changes:
                    record_audit(
                        db,
                        request,
                        owner_id,
                        "order_updated",
                        matched_order.id,
                        {"status": matched_order.status, "updated_fields": updated_fields},
                    )
                    db.commit()
                    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == matched_order.id)).unique().first()
                    return ChatResponse(
                        intent="update_order",
                        route="draft_updated",
                        response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: {', '.join(applied_changes)}. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                        extracted=extraction_data,
                        order=order_to_out(refreshed),
                    )

                item_desc = ", ".join(f"{it.quantity}x {it.product.name}" for it in matched_order.items)
                response = (
                    f"Dạ shop tìm thấy đơn nháp #{matched_order.id[:8]} ({item_desc} · {matched_order.total_amount:,} VND. "
                    f"Người nhận: {matched_order.customer_name}, SĐT: {matched_order.phone}, Đ/c: {matched_order.address}). "
                    f"Bạn muốn chỉnh sửa thông tin gì cho đơn này ạ? (Địa chỉ nhận hàng, số điện thoại, tên người nhận hoặc số lượng?)"
                )
                _pending_session_updates[owner_id] = {
                    "target_order_id": matched_order.id,
                    "updated_at": time.time(),
                }
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "answered"})
                db.commit()
                return ChatResponse(intent="update_order", route="answered", response=response, extracted=extraction_data, order=order_to_out(matched_order))
            elif "#" in body.message or any(w in message_n for w in ("don", "ma")):
                response = f"Shop không tìm thấy đơn nháp nào có mã #{matched_hex} của bạn. Bạn kiểm tra lại mã đơn ở bảng bên phải nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data)

    # 0.2 Multi-turn Follow-up for Active Order Update Session
    active_up = _pending_session_updates.get(owner_id)
    if active_up and (time.time() - active_up.get("updated_at", 0) > 1800):
        _pending_session_updates.pop(owner_id, None)
        active_up = None

    if active_up and not order_id_match:
        target_id = active_up.get("target_order_id")
        target_order = None
        if target_id:
            target_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id == target_id, Order.status == "pending_confirmation")
            ).unique().first()

        if target_order:
            waiting_for = active_up.get("waiting_for")
            msg_updates = extract_order_update_fields(body.message)

            # Check if user is indicating WHICH field they want to update
            wants_change_addr = any(w in message_n for w in ("dia chi", "noi nhan", "giao ve", "nhan o", "ship ve", "chuyen ve"))
            wants_change_phone = any(w in message_n for w in ("sdt", "so dien thoai", "phone"))
            wants_change_name = any(w in message_n for w in ("ten nguoi nhan", "ten", "doi ten", "sua ten"))
            wants_change_qty = any(w in message_n for w in ("so luong", "sl", "doi so luong", "sua so luong"))
            wants_add_prod = _is_add_to_draft_command(message_n) or any(w in message_n for w in ("mua them", "mua nua")) or waiting_for == "product_to_add"
            wants_change_prod = (not wants_add_prod) and any(w in message_n for w in ("mat hang", "san pham", "sp", "mon", "doi mon", "doi sp", "chinh mat hang", "sua mat hang", "thay mat hang", "doi hang", "doi san pham", "chinh san pham"))

            if wants_add_prod and not candidates_for_message(db, body.message):
                active_up["waiting_for"] = "product_to_add"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn mua thêm sản phẩm nào vào đơn #{target_order.id[:8]} ạ? Bạn cho shop biết tên sản phẩm và màu/size hoặc loại (ví dụ: thêm 1 ly sứ trắng, thêm 2 trà xanh 250g...) nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_prod and not candidates_for_message(db, body.message):
                active_up["waiting_for"] = "product"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi đơn #{target_order.id[:8]} sang sản phẩm nào ạ? Bạn nhắn tên sản phẩm hoặc SKU giúp shop nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_addr and not msg_updates.get("address"):
                active_up["waiting_for"] = "address"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi địa chỉ giao hàng của đơn #{target_order.id[:8]} thành địa chỉ nào ạ? Bạn nhắn địa chỉ mới giúp shop nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_phone and not msg_updates.get("phone"):
                active_up["waiting_for"] = "phone"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi số điện thoại của đơn #{target_order.id[:8]} thành số nào ạ? Bạn nhắn số điện thoại mới giúp shop nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_name and not msg_updates.get("customer_name"):
                active_up["waiting_for"] = "customer_name"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi tên người nhận của đơn #{target_order.id[:8]} thành tên gì ạ? Bạn nhắn tên mới giúp shop nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_qty and not msg_updates.get("quantity"):
                active_up["waiting_for"] = "quantity"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi số lượng cho đơn #{target_order.id[:8]} thành bao nhiêu cái ạ?"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "update_order", "route": "ask"})
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            # 0. Check removal first
            rem_resp = handle_remove_product_from_order(
                db, target_order, body.message, message_n, owner_id, request, extraction_data, suspicious
            )
            if rem_resp:
                _pending_session_updates.pop(owner_id, None)
                return rem_resp

            # 0.05 Check adding product to the currently selected target_order
            if _is_add_to_draft_command(message_n) or waiting_for == "product_to_add":
                add_cands = candidates_for_message(db, body.message)
                add_qty = detect_quantity(body.message) or (extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1)
                if len(add_cands) == 1:
                    return _add_item_to_draft_order(db, request, owner_id, target_order, add_cands[0], add_qty, extraction_data)
                elif len(add_cands) > 1:
                    _pending_session_drafts[owner_id] = {
                        "action": "add_to_existing",
                        "order_id": target_order.id,
                        "sku": None,
                        "product_name": add_cands[0]["name"],
                        "quantity": add_qty,
                        "candidates": add_cands,
                        "updated_at": time.time(),
                    }
                    return ChatResponse(
                        intent="update_order",
                        route="ask",
                        response=f"Dạ đơn #{target_order.id[:8]} shop thấy sản phẩm '{add_cands[0]['name']}' có nhiều biến thể. Bạn muốn thêm loại nào ạ? " + format_candidate_choices(add_cands),
                        extracted=extraction_data,
                        order=order_to_out(target_order),
                    )

            # 0.1 Check swap
            is_direct = (waiting_for in ("product", "product_variant"))
            swap_resp = handle_swap_product_in_order(
                db, target_order, body.message, message_n, owner_id, request, extraction_data, catalog, is_direct_swap=is_direct, suspicious=suspicious
            )
            if swap_resp:
                _pending_session_updates.pop(owner_id, None)
                return swap_resp

            # Now check if user provided the new value:
            # 1. Address
            addr_val = msg_updates.get("address")
            if not addr_val and waiting_for == "address":
                clean_cand = re.sub(r"^(?:thành|là|la|sang|về|ve|địa chỉ là|dia chi la|đổi thành|doi thanh|sang dia chi)\s*[:：]?", "", body.message, flags=re.IGNORECASE).strip(" ,.;:")
                if clean_cand:
                    addr_val = clean_cand

            if not addr_val and not waiting_for:
                addr_ind = ("toa", "toà", "tang", "tầng", "xa", "xã", "phuong", "phường", "quan", "quận", "huyen", "huyện", "duong", "đường", "pho", "phố", "thon", "thôn", "xom", "xóm", "ap", "ấp", "ban", "bản", "ngo", "ngõ", "ngach", "ngách", "so ", "số ", "ha noi", "hcm", "da nang", "tp.", "tinh", "tỉnh", "kdt")
                if any(ind in message_n for ind in addr_ind) and not any(w in message_n for w in ("mat hang", "san pham", "sp", "mon", "chinh", "sua", "doi", "them", "bot", "thay")):
                    addr_val = body.message.strip()

            if addr_val:
                addr_err = _validate_chat_update_fields(address=addr_val)
                if addr_err:
                    return ChatResponse(intent="update_order", route="ask", response=addr_err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.address = addr_val
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "updated_fields": ["address"]})
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: địa chỉ nhận hàng đổi thành '{addr_val}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 2. Phone
            phone_val = msg_updates.get("phone")
            if not phone_val and (waiting_for == "phone" or re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", body.message)):
                pm = re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", body.message)
                if pm:
                    phone_val = re.sub(r"[\s.-]", "", pm.group(0))

            if phone_val:
                phone_err = _validate_chat_update_fields(phone=phone_val)
                if phone_err:
                    return ChatResponse(intent="update_order", route="ask", response=phone_err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.phone = phone_val
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "updated_fields": ["phone"]})
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: số điện thoại đổi thành '{phone_val}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 3. Name
            name_val = msg_updates.get("customer_name")
            if not name_val and waiting_for == "customer_name":
                clean_n = re.sub(r"^(?:thành|là|la|tên là|doi thanh|sang tên)\s*[:：]?", "", body.message, flags=re.IGNORECASE).strip(" ,.;:")
                if clean_n:
                    name_val = clean_n

            if name_val:
                name_err = _validate_chat_update_fields(customer_name=name_val)
                if name_err:
                    return ChatResponse(intent="update_order", route="ask", response=name_err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.customer_name = name_val
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "updated_fields": ["customer_name"]})
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: tên người nhận đổi thành '{name_val}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 4. Quantity
            qty_val = msg_updates.get("quantity") or (detect_quantity(body.message) if waiting_for == "quantity" or any(w in message_n for w in ("cai", "ao", "hop", "ly")) else None)
            if qty_val is not None:
                qty_err = _validate_chat_update_fields(quantity=qty_val)
                if qty_err:
                    return ChatResponse(intent="update_order", route="ask", response=qty_err, extracted=extraction_data, order=order_to_out(target_order))
                if len(target_order.items) == 1:
                    order_item = target_order.items[0]
                    inv = db.get(Inventory, order_item.sku)
                    if not inv or qty_val > inv.available_quantity:
                        avail = inv.available_quantity if inv else 0
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ cho số lượng {qty_val}. Đơn #{target_order.id[:8]} chưa thay đổi.",
                            extracted=extraction_data,
                        )
                    order_item.quantity = qty_val
                    target_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in target_order.items)
                    _pending_session_updates.pop(owner_id, None)
                    record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "updated_fields": ["quantity"]})
                    db.commit()
                    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                    return ChatResponse(
                        intent="update_order",
                        route="draft_updated",
                        response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: số lượng đổi thành {qty_val} cái (tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                        extracted=extraction_data,
                        order=order_to_out(refreshed),
                    )

    # 1. Standard Price/Stock questions always answered directly
    if extracted.intent in ("check_price", "check_stock"):
        candidates = candidates_for_message(db, body.message)
        if not candidates:
            route = "ask"
            response = explain_missing_catalog_match(catalog, body.message)
        elif len(candidates) > 1:
            route = "ask"
            response = "Có nhiều biến thể phù hợp. Bạn xác nhận giúp màu/size hoặc dung tích: " + format_candidate_choices(candidates)
        else:
            item = candidates[0]
            if extracted.intent == "check_price":
                # Keep wording straightforward, without any LLM-generated price.
                response = f"{item['name']} (SKU {item['sku']}) có giá {item['unit_price']:,} {item['currency']}."
            else:
                qty = item["available_quantity"]
                if qty > 0:
                    response = f"{item['name']} (SKU {item['sku']}) còn {qty} sản phẩm."
                else:
                    alt_variants = [
                        p for p in catalog
                        if p["name"] == item["name"] and p["sku"] != item["sku"] and p.get("available_quantity", 0) > 0
                    ]
                    if alt_variants:
                        alt = alt_variants[0]
                        var_desc = ", ".join(str(v) for v in (alt.get("color"), alt.get("size")) if v)
                        response = f"Dạ {item['name']} ({item.get('color') or ''} size {item.get('size') or ''}, SKU {item['sku']}) hiện đã hết hàng rồi ạ. Bạn có thể tham khảo biến thể {var_desc} (còn {alt['available_quantity']} sản phẩm) nhé!"
                    else:
                        response = f"{item['name']} (SKU {item['sku']}) hiện đã hết hàng."
            route = "answered"
        record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
        db.commit()
        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

    # 2. Check if this is a follow-up turn for an active pending draft
    pending = _pending_session_drafts.get(owner_id)
    if pending and time.time() - pending.get("updated_at", 0) > 1800:
        _pending_session_drafts.pop(owner_id, None)
        _pending_session_updates.pop(owner_id, None)
        pending = None

    candidates = candidates_for_message(db, body.message)

    # If user explicitly wants to add an item to an existing draft order, do not let a stale non-add pending draft hijack the turn
    if pending and _is_add_to_draft_command(message_n) and pending.get("action") != "add_to_existing":
        existing_draft = _resolve_target_draft_order(db, owner_id, body.order_id, body.message)
        if existing_draft:
            _pending_session_drafts.pop(owner_id, None)
            pending = None

    if pending and extracted.intent not in ("update_order",):
        supp = extract_supplemental_info(body.message)
        if len(candidates) == 1:
            pending["sku"] = candidates[0]["sku"]
            pending["product_name"] = candidates[0]["name"]
            pending["candidates"] = candidates
        elif len(candidates) > 1:
            pending["candidates"] = candidates

        if any(supp.values()) or len(candidates) > 0:
            if supp["phone"]:
                pending["phone"] = supp["phone"]
            if supp["customer_name"]:
                pending["customer_name"] = supp["customer_name"]
            if supp["address"]:
                pending["address"] = supp["address"]
            if supp["quantity"]:
                pending["quantity"] = supp["quantity"]

            if pending.get("sku") is None:
                if supp["size"] or supp["color"]:
                    filtered = [
                        c for c in pending.get("candidates", [])
                        if (not supp["size"] or normalize_text(c.get("size")) == normalize_text(supp["size"]))
                        and (not supp["color"] or normalize_text(c.get("color")) == normalize_text(supp["color"]))
                    ]
                    if len(filtered) == 1:
                        pending["sku"] = filtered[0]["sku"]
                        pending["product_name"] = filtered[0]["name"]
                        pending["candidates"] = filtered
                    elif len(filtered) > 1:
                        pending["candidates"] = filtered
                elif candidates:
                    cand_skus = {c["sku"] for c in candidates}
                    filtered = [c for c in pending.get("candidates", []) if c["sku"] in cand_skus]
                    if len(filtered) == 1:
                        pending["sku"] = filtered[0]["sku"]
                        pending["product_name"] = filtered[0]["name"]
                        pending["candidates"] = filtered
                    elif len(filtered) > 1:
                        pending["candidates"] = filtered

            if pending.get("sku") is None:
                route = "ask"
                if pending.get("action") == "add_to_existing":
                    response = "Dạ shop thấy có nhiều biến thể, chưa thêm vào đơn để tránh nhầm lẫn. Bạn chọn: " + format_candidate_choices(pending.get("candidates", []))
                else:
                    response = "Mình tìm thấy nhiều biến thể, chưa tạo đơn để tránh chọn sai. Bạn xác nhận: " + format_candidate_choices(pending.get("candidates", []))
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "create_order", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            inv = db.get(Inventory, pending["sku"])
            qty = pending.get("quantity", 1)
            if not inv or qty > inv.available_quantity:
                available = inv.available_quantity if inv else 0
                route = "ask"
                response = f"Sản phẩm chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "create_order", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            if pending.get("action") == "add_to_existing" and pending.get("order_id"):
                existing_order = db.scalars(
                    select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                    .where(Order.id == pending["order_id"], Order.owner_id == owner_id, Order.status == "pending_confirmation")
                ).unique().first()
                product_data = next((c for c in catalog if c["sku"] == pending["sku"]), None)
                if existing_order and product_data:
                    return _add_item_to_draft_order(db, request, owner_id, existing_order, product_data, qty, extraction_data)
                _pending_session_drafts.pop(owner_id, None)
                return ChatResponse(
                    intent="update_order",
                    route="ask",
                    response="Không tìm thấy đơn nháp hoặc sản phẩm hợp lệ để thêm vào đơn. Bạn kiểm tra lại giúp shop nhé.",
                    extracted=extraction_data,
                )

            missing_fields = get_human_missing_fields(
                [], pending.get("customer_name"), pending.get("phone"), pending.get("address")
            )

            if missing_fields:
                pending["updated_at"] = time.time()
                p_name = pending.get("product_name") or "sản phẩm"
                missing_str = ", ".join(missing_fields)
                response = f"Dạ shop đã ghi nhận bạn muốn đặt {qty}x {p_name}. Để chốt đơn gửi về cho bạn ngay, bạn bổ sung giúp shop: {missing_str} nhé!"
                route = "needs_information"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "create_order", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            try:
                created = create_order_from_payload(
                    db, request, owner_id,
                    OrderCreate(
                        items=[{"sku": pending["sku"], "quantity": qty}],
                        customer_name=pending["customer_name"],
                        phone=pending["phone"],
                        address=pending["address"],
                    ),
                )
                _pending_session_drafts.pop(owner_id, None)
                _pending_session_updates.pop(owner_id, None)
                route = "draft_created"
                response = f"Đã tạo đơn nháp {created.id[:8]} với {qty} sản phẩm. Tổng tiền {created.total_amount:,} VND. Vui lòng kiểm tra và xác nhận trên website."
                record_audit(db, request, owner_id, "chat_processed", created.id, {"intent": "create_order", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data, order=order_to_out(created))
            except HTTPException as exc:
                route = "ask"
                response = str(exc.detail)
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "create_order", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

    # 3. New create_order intent
    if extracted.intent == "create_order":
        if len(candidates) == 0:
            existing_order = _resolve_target_draft_order(db, owner_id, body.order_id, body.message)
            if existing_order and any(w in message_n for w in ("them", "mua them", "don vua tao", "don nay", "don luc nay", "bo sung", "mua nua", "vao don nhap")):
                route = "ask"
                response = f"Dạ shop ghi nhận bạn muốn thêm sản phẩm vào đơn nháp #{existing_order.id[:8]}. Bạn muốn mua thêm món nào ạ? Bạn cho mình xin tên món và màu/size hoặc loại (ví dụ: thêm 1 ly sứ trắng, thêm 2 trà xanh 250g...) nhé!"
                _pending_session_updates[owner_id] = {
                    "target_order_id": existing_order.id,
                    "waiting_for": "product_to_add",
                    "updated_at": time.time(),
                }
            else:
                route = "ask"
                response = explain_missing_catalog_match(catalog, body.message)
        elif len(candidates) > 1:
            route = "ask"
            existing_order = None
            if _is_add_to_draft_command(message_n) or body.order_id or _pending_session_updates.get(owner_id, {}).get("waiting_for") == "product_to_add":
                existing_order = _resolve_target_draft_order(db, owner_id, body.order_id, body.message)

            if existing_order:
                response = f"Dạ đơn #{existing_order.id[:8]} shop thấy sản phẩm '{candidates[0]['name']}' có nhiều biến thể. Bạn muốn thêm loại nào ạ? " + format_candidate_choices(candidates)
                _pending_session_drafts[owner_id] = {
                    "action": "add_to_existing",
                    "order_id": existing_order.id,
                    "sku": None,
                    "product_name": candidates[0]["name"],
                    "quantity": extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1,
                    "candidates": candidates,
                    "updated_at": time.time(),
                }
            else:
                response = "Mình tìm thấy nhiều biến thể, chưa tạo đơn để tránh chọn sai. Bạn xác nhận: " + format_candidate_choices(candidates)
                _pending_session_drafts[owner_id] = {
                    "sku": None,
                    "product_name": candidates[0]["name"],
                    "quantity": extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1,
                    "candidates": candidates,
                    "customer_name": extracted.customer.name,
                    "phone": extracted.customer.phone,
                    "address": extracted.customer.address,
                    "updated_at": time.time(),
                }
        else:
            product = candidates[0]
            quantity = extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1
            inventory = db.get(Inventory, product["sku"])
            if not inventory or quantity > inventory.available_quantity:
                available = inventory.available_quantity if inventory else 0
                route = "ask"
                response = f"Sản phẩm chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
            else:
                customer = extracted.customer
                missing = list(extracted.missing_information)
                if not customer.name:
                    missing.append("recipient_name")
                if not customer.phone:
                    missing.append("phone_number")
                if not is_complete_address(customer.address):
                    missing.append("full_delivery_address")
                missing = list(dict.fromkeys(missing))
                if missing:
                    # If user is adding to an existing draft order (e.g. "thêm 2 trà xanh" or "thêm 1 COFFEE-500G vào đơn nháp")
                    is_adding = (
                        _is_add_to_draft_command(message_n)
                        or bool(body.order_id)
                        or _pending_session_updates.get(owner_id, {}).get("waiting_for") == "product_to_add"
                    )
                    if is_adding:
                        existing_order = _resolve_target_draft_order(db, owner_id, body.order_id, body.message)
                        if existing_order:
                            return _add_item_to_draft_order(
                                db, request, owner_id, existing_order, product, quantity, extraction_data
                            )

                    missing_fields = get_human_missing_fields(
                        missing, customer.name, customer.phone, customer.address
                    )
                    missing_str = ", ".join(missing_fields)
                    var_parts = [p for p in (product.get("color"), product.get("size")) if p]
                    var_info = f" ({', '.join(var_parts)})" if var_parts else ""
                    p_label = f"{product['name']}{var_info}"
                    response = f"Dạ shop đã ghi nhận bạn muốn đặt {quantity}x {p_label}. Để chốt đơn gửi về cho bạn ngay, bạn bổ sung giúp shop: {missing_str} nhé!"
                    route = "needs_information"
                    _pending_session_drafts[owner_id] = {
                        "sku": product["sku"],
                        "product_name": product["name"],
                        "quantity": quantity,
                        "candidates": candidates,
                        "customer_name": customer.name,
                        "phone": customer.phone,
                        "address": customer.address,
                        "updated_at": time.time(),
                    }
                else:
                    try:
                        created = create_order_from_payload(
                            db, request, owner_id,
                            OrderCreate(
                                items=[{"sku": product["sku"], "quantity": quantity}],
                                customer_name=customer.name,
                                phone=customer.phone,
                                address=customer.address,
                            ),
                        )
                        _pending_session_drafts.pop(owner_id, None)
                        _pending_session_updates.pop(owner_id, None)
                        route = "draft_created"
                        response = f"Đã tạo đơn nháp {created.id[:8]} với {quantity} sản phẩm. Tổng tiền {created.total_amount:,} VND. Vui lòng kiểm tra và xác nhận trên website."
                        record_audit(db, request, owner_id, "chat_processed", created.id, {"intent": extracted.intent, "route": route, "suspicious": suspicious})
                        db.commit()
                        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(created))
                    except HTTPException as exc:
                        route = "ask"
                        response = str(exc.detail)
        record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
        db.commit()
        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

    if extracted.intent == "update_order":
        up_fields = extract_order_update_fields(body.message)
        if extracted.update_quantity and not up_fields["quantity"]:
            up_fields["quantity"] = extracted.update_quantity
        if extracted.customer.address and not up_fields["address"]:
            up_fields["address"] = extracted.customer.address
        if extracted.customer.phone and not up_fields["phone"]:
            up_fields["phone"] = extracted.customer.phone
        if extracted.customer.name and not up_fields["customer_name"]:
            up_fields["customer_name"] = extracted.customer.name

        target_id = (
            body.order_id
            or up_fields.get("order_id_prefix")
            or _pending_session_updates.get(owner_id, {}).get("target_order_id")
        )
        if target_id:
            order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id.like(f"{target_id}%"))
            ).unique().first()
        else:
            drafts = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
                .order_by(Order.created_at.desc())
            ).unique().all()
            if len(drafts) == 1:
                order = drafts[0]
            elif len(drafts) > 1:
                _pending_session_updates[owner_id] = {**up_fields, "updated_at": time.time()}
                draft_ids = ", ".join(f"#{d.id[:8]}" for d in drafts)
                route = "ask"
                response = f"Shop thấy bạn đang có {len(drafts)} đơn nháp ({draft_ids}). Bạn muốn sửa thông tin này cho đơn nào ạ? (Bạn chỉ cần nhắn mã đơn ví dụ #{drafts[0].id[:8]})"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)
            else:
                order = None

        if not order or order.status != "pending_confirmation":
            if "huy" in message_n and candidates_for_message(db, body.message):
                rag_out = rag_engine.answer_knowledge_query(
                    query=f"{body.message} hủy/đổi trả có điều kiện gì?",
                    role=body.role or "customer",
                )
                record_audit(
                    db,
                    request,
                    owner_id,
                    "rag_knowledge_query",
                    details={
                        "intent": "knowledge_query",
                        "rag_status": rag_out.status,
                        "role": body.role or "customer",
                        "index_version": rag_out.index_version,
                        "citation_count": len(rag_out.citations),
                    },
                )
                db.commit()
                return ChatResponse(
                    intent="knowledge_query",
                    route=rag_out.status,
                    response=rag_out.answer,
                    extracted={
                        "intent": "knowledge_query",
                        "rag_status": rag_out.status,
                        "retrieval_debug": rag_out.retrieval_debug,
                        "missing_information": rag_out.missing_information,
                    },
                    rag_status=rag_out.status,
                    citations=rag_out.citations,
                    missing_information=rag_out.missing_information,
                    role=body.role or "customer",
                    index_version=rag_out.index_version,
                )
            route = "ask"
            response = "Shop chưa tìm thấy đơn nháp nào để cập nhật. Bạn kiểm tra lại mã đơn hoặc chọn sản phẩm để tạo đơn nhé!"
            record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
            db.commit()
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

        # 0. Check removal first
        rem_resp = handle_remove_product_from_order(
            db, order, body.message, message_n, owner_id, request, extraction_data, suspicious
        )
        if rem_resp:
            return rem_resp

        # 0.1 Check swap
        swap_resp = handle_swap_product_in_order(
            db, order, body.message, message_n, owner_id, request, extraction_data, catalog, is_direct_swap=False, suspicious=suspicious
        )
        if swap_resp:
            return swap_resp

        validation_err = _validate_chat_update_fields(
            address=up_fields.get("address"),
            phone=up_fields.get("phone"),
            customer_name=up_fields.get("customer_name"),
            quantity=up_fields.get("quantity"),
        )
        if validation_err:
            return ChatResponse(
                intent=extracted.intent,
                route="ask",
                response=validation_err,
                extracted=extraction_data,
                order=order_to_out(order),
            )

        changes = []
        updated_fields: list[str] = []
        if up_fields.get("address"):
            order.address = up_fields["address"]
            changes.append(f"địa chỉ nhận hàng đổi thành '{up_fields['address']}'")
            updated_fields.append("address")
        if up_fields.get("phone"):
            order.phone = up_fields["phone"]
            changes.append(f"số điện thoại đổi thành '{up_fields['phone']}'")
            updated_fields.append("phone")
        if up_fields.get("customer_name"):
            order.customer_name = up_fields["customer_name"]
            changes.append(f"tên người nhận đổi thành '{up_fields['customer_name']}'")
            updated_fields.append("customer_name")
        if up_fields.get("quantity") is not None:
            new_qty = up_fields["quantity"]
            if len(order.items) == 1:
                order_item = order.items[0]
                inv = db.get(Inventory, order_item.sku)
                if not inv or new_qty > inv.available_quantity:
                    route = "ask"
                    response = f"Tồn kho hiện tại không đủ cho số lượng {new_qty}. Đơn chưa thay đổi."
                    record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
                    db.commit()
                    return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)
                order_item.quantity = new_qty
                order.total_amount = sum(i.quantity * i.unit_price_snapshot for i in order.items)
                changes.append(f"số lượng đổi thành {new_qty} cái (tổng tiền {order.total_amount:,} VND)")
                updated_fields.append("quantity")
            else:
                route = "ask"
                response = "Đơn này có nhiều sản phẩm. Bạn vui lòng xác nhận cụ thể sản phẩm cần đổi số lượng nhé."
                record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

        if changes:
            record_audit(db, request, owner_id, "order_updated", order.id, {"status": order.status, "updated_fields": updated_fields})
            db.commit()
            refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
            route = "draft_updated"
            response = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: {', '.join(changes)}. Bạn kiểm tra lại trên bảng đơn hàng nhé!"
            record_audit(db, request, owner_id, "chat_processed", order.id, {"intent": extracted.intent, "route": route, "suspicious": suspicious})
            db.commit()
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(refreshed))
        else:
            item_str = ", ".join(f"{it.quantity}x {it.product.name}" for it in order.items)
            response = f"Dạ đơn nháp #{order.id[:8]} hiện tại: {item_str}. Người nhận: {order.customer_name}, SĐT: {order.phone}, Đ/c: {order.address}. Bạn muốn sửa đổi thông tin gì cho đơn này ạ? (Địa chỉ, số điện thoại, tên hoặc số lượng?)"
            route = "ask"
            record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
            db.commit()
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(order))

    # Phục hồi thông minh cho câu hỏi về hàng/giá nếu intent lọt vào unknown_or_handoff
    if any(w in message_n for w in ("con", "co", "gia", "bao nhieu", "nhieu", "ton kho", "het")):
        candidates = candidates_for_message(db, body.message)
        if candidates:
            if len(candidates) == 1:
                item = candidates[0]
                qty = item["available_quantity"]
                status_str = f"còn {qty} sản phẩm" if qty > 0 else "hiện đã hết hàng"
                route = "answered"
                response = f"Dạ {item['name']} (SKU {item['sku']}) có giá {item['unit_price']:,} {item['currency']} và {status_str} bạn nhé!"
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "check_stock", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)
            else:
                route = "ask"
                response = "Có nhiều biến thể phù hợp. Bạn xác nhận giúp màu/size hoặc dung tích: " + format_candidate_choices(candidates)
                record_audit(db, request, owner_id, "chat_processed", details={"intent": "check_stock", "route": route, "suspicious": suspicious})
                db.commit()
                return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)
        else:
            suggestion = explain_missing_catalog_match(catalog, body.message)
            route = "ask"
            response = suggestion
            record_audit(db, request, owner_id, "chat_processed", details={"intent": "check_stock", "route": route, "suspicious": suspicious})
            db.commit()
            return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)

    route = "handoff"
    response = "Mình chưa đủ thông tin để xử lý an toàn. Bạn diễn đạt lại yêu cầu hoặc chuyển nhân viên hỗ trợ nhé."
    record_audit(db, request, owner_id, "chat_processed", details={"intent": extracted.intent, "route": route, "suspicious": suspicious})
    db.commit()
    return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)


def _resolve_order_product_context(db: Session, owner_id: str, order_id: str | None, query_text: str) -> str:
    """If the user asks about 'mẫu này / sản phẩm này / đơn này' while editing an order, attach the order's product names/SKUs."""
    q_norm = normalize_text(query_text)
    if re.search(r"\b(?:ao|thun|tshirt|ly|coc|mug|ca phe|coffee|tra xanh|tea|tui|bag)\b", q_norm):
        return query_text
    if not any(k in q_norm for k in ("mau nay", "san pham nay", "sp nay", "don nay", "mon nay")):
        return query_text

    target_id = order_id or _pending_session_updates.get(owner_id, {}).get("target_order_id")
    order = None
    if target_id:
        order = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.owner_id == owner_id, Order.id.like(f"{target_id}%"))
        ).unique().first()
    if not order:
        order = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
            .order_by(Order.created_at.desc())
        ).unique().first()
    if order and order.items:
        prod_context = ", ".join(
            f"{it.product.name} mã {it.sku}" if it.product else it.sku
            for it in order.items
        )
        return f"{query_text} ({prod_context})"
    pending_draft = _pending_session_drafts.get(owner_id)
    if pending_draft and pending_draft.get("product_name"):
        sku_str = f" mã {pending_draft['sku']}" if pending_draft.get("sku") else ""
        return f"{query_text} ({pending_draft['product_name']}{sku_str})"
    return query_text


def handle_chat(db: Session, request: Request, owner_id: str, body: ChatRequest) -> ChatResponse:
    role = body.role or "customer"
    active_ver = str(rag_engine.manifest.get("corpus_version", "1.0"))

    if body.order_id:
        existing_up = _pending_session_updates.get(owner_id) or {}
        _pending_session_updates[owner_id] = {
            **existing_up,
            "target_order_id": body.order_id,
            "updated_at": time.time(),
        }

    route_kind = classify_conversation_route(body.message)
    msg_norm = normalize_text(body.message)

    # If an order is actively selected for editing and the message is a direct modification command without question intent, route to order_flow
    if route_kind == "knowledge_query" and (body.order_id or owner_id in _pending_session_updates):
        has_question_intent = (
            "?" in body.message
            or any(
                q in msg_norm
                for q in (
                    "the nao", "ra sao", "la gi", "dieu kien", "chinh sach", "bao hanh",
                    "doi tra", "thieu hang", "chat lieu", "mau/size", "gia tham khao",
                    "phu hop", "co duoc", "khong", "bao lau", "huong dan", "thong so",
                )
            )
        )
        has_direct_edit_cmd = any(
            u in msg_norm
            for u in (
                "doi thanh", "sua thanh", "doi sang", "thay bang", "doi dia chi",
                "sua dia chi", "doi sdt", "sua sdt", "doi ten", "sua ten", "doi so luong",
            )
        )
        if has_direct_edit_cmd and not has_question_intent:
            route_kind = "order_flow"

    if route_kind == "ambiguous_handoff":
        _, reason_msg = is_ambiguous_or_risky_order_message(body.message)
        resp_text = reason_msg or "Yêu cầu còn mơ hồ hoặc vượt phạm vi tự động xử lý. Bạn vui lòng xác nhận rõ thông tin hoặc chuyển nhân viên hỗ trợ nhé."
        record_audit(
            db,
            request,
            owner_id,
            "chat_processed",
            details={"intent": "unknown_or_handoff", "route": "handoff", "role": role},
        )
        db.commit()
        return ChatResponse(
            intent="unknown_or_handoff",
            route="handoff",
            response=resp_text,
            extracted={"intent": "unknown_or_handoff", "requires_human_review": True},
            rag_status="handoff",
            citations=[],
            missing_information="ambiguous_or_unsafe_request",
            role=role,
            index_version=active_ver,
        )

    if route_kind == "knowledge_query":
        effective_query = _resolve_order_product_context(db, owner_id, body.order_id, body.message)
        rag_out = rag_engine.answer_knowledge_query(query=effective_query, role=role)
        record_audit(
            db,
            request,
            owner_id,
            "rag_knowledge_query",
            details={
                "intent": "knowledge_query",
                "rag_status": rag_out.status,
                "role": role,
                "index_version": rag_out.index_version,
                "citation_count": len(rag_out.citations),
            },
        )
        db.commit()
        return ChatResponse(
            intent="knowledge_query",
            route=rag_out.status,
            response=rag_out.answer,
            extracted={
                "intent": "knowledge_query",
                "rag_status": rag_out.status,
                "retrieval_debug": rag_out.retrieval_debug,
                "missing_information": rag_out.missing_information,
            },
            rag_status=rag_out.status,
            citations=rag_out.citations,
            missing_information=rag_out.missing_information,
            role=role,
            index_version=rag_out.index_version,
        )

    if route_kind == "mixed_query":
        knowledge_part, action_part = split_mixed_query(body.message)
        effective_k_part = _resolve_order_product_context(db, owner_id, body.order_id, knowledge_part)
        rag_out = rag_engine.answer_knowledge_query(query=effective_k_part, role=role)
        action_req = ChatRequest(message=action_part, order_id=body.order_id, role=role)
        order_resp = _handle_order_flow(db, request, owner_id, action_req)

        combined_text = (
            f"📘 [Thông tin tra cứu tài liệu ({rag_out.status})]:\n{rag_out.answer}\n\n"
            f"🛒 [Kiểm soát thao tác đơn hàng ({order_resp.route})]:\n{order_resp.response}"
        )
        record_audit(
            db,
            request,
            owner_id,
            "mixed_query_processed",
            order_id=order_resp.order.id if order_resp.order else None,
            details={
                "intent": "mixed_query",
                "rag_status": rag_out.status,
                "order_route": order_resp.route,
                "role": role,
                "index_version": rag_out.index_version,
                "citation_count": len(rag_out.citations),
            },
        )
        db.commit()
        return ChatResponse(
            intent="mixed_query",
            route=order_resp.route,
            response=combined_text,
            extracted={
                "intent": "mixed_query",
                "knowledge_part": knowledge_part,
                "action_part": action_part,
                "rag_status": rag_out.status,
                "order_extracted": order_resp.extracted,
                "retrieval_debug": rag_out.retrieval_debug,
            },
            order=order_resp.order,
            rag_status=rag_out.status,
            citations=rag_out.citations,
            missing_information=rag_out.missing_information,
            role=role,
            index_version=rag_out.index_version,
        )

    order_resp = _handle_order_flow(db, request, owner_id, body)
    order_resp.role = role
    order_resp.index_version = active_ver
    return order_resp


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if db.scalar(select(Product.sku).limit(1)):
            return
        try:
            raw_items = json.loads(SEED_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_items = []
        for item in raw_items:
            product = Product(
                sku=item["sku"], name=item["name"], aliases_json=json.dumps(item["aliases"], ensure_ascii=False),
                category=item["category"], color=item.get("color"), size=item.get("size"),
                unit_price=int(item["unit_price"]), currency=item.get("currency", "VND"), active=True,
            )
            db.add(product)
            db.add(Inventory(sku=item["sku"], available_quantity=int(item.get("available_quantity", 0))))
        db.commit()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    ok, _ = rag_engine.verify_integrity()
    return {
        "status": "ok" if ok else "degraded",
        "llm_mode": llm_client.mode,
        "active_model": llm_client.model_id if llm_client.mode == "api" else "mock",
        "model_pool": llm_client.model_pool if llm_client.mode == "api" else [],
        "prompt_version": PROMPT_VERSION,
        "rag_prompt_version": RAG_PROMPT_VERSION,
        "index_version": rag_engine.manifest.get("index_version", "idx-v1.0"),
        "corpus_version": rag_engine.manifest.get("corpus_version", "1.0"),
        "rag_integrity_ok": ok,
    }


@app.get("/api/session")
def get_session(request: Request):
    _, csrf_token = ensure_session(request)
    return {"session_ready": True, "csrf_token": csrf_token}


@app.get("/api/products", response_model=list[ProductOut])
def list_products(db: Session = Depends(get_db)):
    products = db.scalars(select(Product).where(Product.active.is_(True)).order_by(Product.category, Product.name, Product.sku)).all()
    return [product_to_out(product, db.get(Inventory, product.sku)) for product in products]


@app.get("/api/products/{sku}", response_model=ProductOut)
def product_detail(sku: str, db: Session = Depends(get_db)):
    product = db.get(Product, sku)
    if not product or not product.active:
        raise HTTPException(status_code=404, detail="Không tìm thấy sản phẩm.")
    return product_to_out(product, db.get(Inventory, sku))


@app.post("/api/orders", response_model=OrderOut, status_code=status.HTTP_201_CREATED)
def create_order(
    payload: OrderCreate,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    try:
        order = create_order_from_payload(db, request, owner_id, payload)
        return order_to_out(order)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể lưu đơn hàng. Vui lòng thử lại.")


@app.get("/api/orders/my", response_model=list[OrderOut])
def list_my_orders(request: Request, db: Session = Depends(get_db)):
    owner_id, _ = ensure_session(request)
    orders = db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
        .where(Order.owner_id == owner_id).order_by(Order.created_at.desc())
    ).unique().all()
    return [order_to_out(order) for order in orders]


@app.get("/api/orders/{order_id}", response_model=OrderOut)
def read_order(order_id: str, request: Request, db: Session = Depends(get_db)):
    owner_id, _ = ensure_session(request)
    return order_to_out(get_owned_order(db, order_id, owner_id))


@app.patch("/api/orders/{order_id}", response_model=OrderOut)
def update_order(
    order_id: str,
    payload: OrderUpdate,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    order = get_owned_order(db, order_id, owner_id)
    if order.status != "pending_confirmation":
        raise HTTPException(status_code=409, detail="Chỉ được sửa đơn nháp đang chờ xác nhận.")
    try:
        if payload.customer_name:
            order.customer_name = payload.customer_name
        if payload.phone:
            order.phone = payload.phone
        if payload.address:
            order.address = payload.address
        if payload.items is not None:
            requested: dict[str, int] = {}
            for item in payload.items:
                requested[item.sku] = requested.get(item.sku, 0) + item.quantity
            products = []
            total = 0
            for sku, quantity in requested.items():
                product = db.get(Product, sku)
                inventory = db.get(Inventory, sku)
                if not product or not product.active or not inventory:
                    raise HTTPException(status_code=422, detail=f"SKU không tồn tại hoặc đã ngừng bán: {sku}")
                if quantity > inventory.available_quantity:
                    raise HTTPException(status_code=409, detail=f"SKU {sku} chỉ còn {inventory.available_quantity} sản phẩm.")
                products.append((product, quantity))
                total += product.unit_price * quantity
            order.items.clear()
            db.flush()
            for product, quantity in products:
                order.items.append(OrderItem(sku=product.sku, quantity=quantity, unit_price_snapshot=product.unit_price))
            order.total_amount = total
        record_audit(db, request, owner_id, "order_updated", order.id, {"status": order.status, "item_count": len(order.items)})
        db.commit()
    except HTTPException:
        db.rollback()
        raise
    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
    return order_to_out(refreshed)


@app.delete("/api/orders/{order_id}")
def delete_order(
    order_id: str,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    order = get_owned_order(db, order_id, owner_id)
    record_audit(db, request, owner_id, "order_deleted", order.id, {"status": order.status})
    db.delete(order)
    db.commit()
    return {"status": "deleted", "order_id": order_id}


@app.post("/api/orders/clear")
def clear_orders(
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    orders = db.scalars(select(Order).where(Order.owner_id == owner_id)).all()
    count = len(orders)
    for o in orders:
        db.delete(o)
    _pending_session_drafts.pop(owner_id, None)
    _pending_session_updates.pop(owner_id, None)
    record_audit(db, request, owner_id, "orders_cleared", details={"count": count})
    db.commit()
    return {"status": "cleared", "count": count}


@app.post("/api/chat/process", response_model=ChatResponse)
def process_chat(
    payload: ChatRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    return handle_chat(db, request, owner_id, payload)


@app.post("/api/rag/query", response_model=KnowledgeOutputContract)
def rag_query_endpoint(
    payload: KnowledgeQueryRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    contract = rag_engine.answer_knowledge_query(
        query=payload.query,
        role=payload.role,
        top_k=payload.top_k,
    )
    record_audit(
        db,
        request,
        owner_id,
        "rag_direct_query",
        details={
            "status": contract.status,
            "role": payload.role,
            "index_version": contract.index_version,
            "citation_count": len(contract.citations),
        },
    )
    db.commit()
    return contract


@app.get("/api/rag/status")
def rag_status_endpoint(
    role: str = "customer",
):
    if role not in ("customer", "staff", "admin"):
        raise HTTPException(status_code=422, detail="Role không hợp lệ.")
    status_data = rag_engine.get_index_status(role=role)  # type: ignore[arg-type]
    if not status_data.get("allowed"):
        raise HTTPException(status_code=403, detail=status_data.get("detail", "Access denied"))
    return status_data


@app.get("/api/rag/documents/{doc_id}")
def rag_document_detail(
    doc_id: str,
    role: str = "customer",
):
    if role not in ("customer", "staff", "admin"):
        raise HTTPException(status_code=422, detail="Role không hợp lệ.")
    allowed_levels = ROLE_ALLOWED_ACCESS.get(role, {"public"})
    doc_meta = next((d for d in rag_engine.manifest.get("documents", []) if d["doc_id"] == doc_id), None)
    if not doc_meta:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tài liệu {doc_id} trong Index hiện hành.")
    if doc_meta.get("access_level") not in allowed_levels:
        raise HTTPException(
            status_code=403,
            detail=f"Truy cập bị từ chối: Tài liệu {doc_id} yêu cầu quyền '{doc_meta.get('access_level')}', vai trò hiện tại là '{role}'.",
        )
    docs_dir = (DATA_DIR / "documents").resolve()
    doc_path = (BASE_DIR / doc_meta["source"]).resolve()
    if not doc_path.is_relative_to(docs_dir) or not doc_path.is_file():
        raise HTTPException(status_code=404, detail="File nguồn của tài liệu không tồn tại.")
    doc_chunks = [
        {
            "chunk_id": c["chunk_id"],
            "section_title": c["section_title"],
            "start_offset": c["start_offset"],
            "end_offset": c["end_offset"],
            "skus": c.get("skus", []),
            "text": c["text"],
        }
        for c in rag_engine.chunks
        if c["doc_id"] == doc_id
    ]
    return {
        "doc_id": doc_meta["doc_id"],
        "title": doc_meta["title"],
        "source": doc_meta["source"],
        "version": doc_meta["version"],
        "access_level": doc_meta["access_level"],
        "doc_type": doc_meta["doc_type"],
        "content": doc_path.read_text(encoding="utf-8"),
        "chunks": doc_chunks,
    }


@app.post("/api/rag/reindex")
def rag_reindex_endpoint(
    payload: ReindexRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    if payload.role != "admin":
        record_audit(
            db,
            request,
            owner_id,
            "rag_reindex_denied",
            details={"attempted_role": payload.role, "target_version": payload.target_version},
        )
        db.commit()
        raise HTTPException(status_code=403, detail="Chỉ Quản trị viên (admin) mới có quyền thực hiện Re-index dữ liệu.")
    manifest = rag_engine.build_and_activate_index(
        version=payload.target_version,
        reason=payload.reason or f"Admin re-index to version {payload.target_version}",
    )
    record_audit(
        db,
        request,
        owner_id,
        "rag_reindex_completed",
        details={
            "role": payload.role,
            "index_version": manifest.get("index_version"),
            "corpus_version": manifest.get("corpus_version"),
            "chunk_count": manifest.get("chunk_count"),
        },
    )
    db.commit()
    return {
        "status": "reindexed",
        "index_version": manifest.get("index_version"),
        "corpus_version": manifest.get("corpus_version"),
        "chunk_count": manifest.get("chunk_count"),
        "cache_cleared": True,
        "manifest": manifest,
    }


@app.post("/api/rag/rollback")
def rag_rollback_endpoint(
    payload: RollbackRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    if payload.role != "admin":
        record_audit(
            db,
            request,
            owner_id,
            "rag_rollback_denied",
            details={"attempted_role": payload.role, "target_version": payload.target_version},
        )
        db.commit()
        raise HTTPException(status_code=403, detail="Chỉ Quản trị viên (admin) mới có quyền thực hiện Rollback Index.")
    manifest = rag_engine.rollback_to_version(target_version=payload.target_version)
    record_audit(
        db,
        request,
        owner_id,
        "rag_rollback_completed",
        details={
            "role": payload.role,
            "index_version": manifest.get("index_version"),
            "corpus_version": manifest.get("corpus_version"),
        },
    )
    db.commit()
    return {
        "status": "rolled_back",
        "index_version": manifest.get("index_version"),
        "corpus_version": manifest.get("corpus_version"),
        "cache_cleared": True,
        "manifest": manifest,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
