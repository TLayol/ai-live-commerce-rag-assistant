from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.validators import is_complete_address


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProductOut(StrictSchema):
    sku: str
    name: str
    aliases: list[str]
    category: str
    color: str | None
    size: str | None
    unit_price: int
    currency: str
    available_quantity: int
    in_stock: bool


class OrderItemCreate(StrictSchema):
    sku: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=100)


class OrderCreate(StrictSchema):
    items: list[OrderItemCreate] = Field(min_length=1, max_length=20)
    customer_name: str = Field(min_length=2, max_length=120)
    phone: str = Field(min_length=8, max_length=32)
    address: str = Field(min_length=8, max_length=300)

    @field_validator("phone")
    @classmethod
    def phone_has_digits(cls, value: str) -> str:
        digits = "".join(ch for ch in value if ch.isdigit())
        if not (8 <= len(digits) <= 15):
            raise ValueError("Số điện thoại cần có từ 8 đến 15 chữ số.")
        return value

    @field_validator("address")
    @classmethod
    def address_is_complete(cls, value: str) -> str:
        if not is_complete_address(value):
            raise ValueError("Địa chỉ giao hàng cần cụ thể hơn (ví dụ số nhà/tòa nhà, xã/phường, quận/huyện, tỉnh/thành).")
        return value


class OrderUpdate(StrictSchema):
    items: list[OrderItemCreate] | None = Field(default=None, min_length=1, max_length=20)
    customer_name: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = Field(default=None, min_length=8, max_length=32)
    address: str | None = Field(default=None, min_length=10, max_length=300)

    @field_validator("phone")
    @classmethod
    def phone_has_digits(cls, value: str | None) -> str | None:
        if value is None:
            return None
        digits = "".join(ch for ch in value if ch.isdigit())
        if not (8 <= len(digits) <= 15):
            raise ValueError("Số điện thoại cần có từ 8 đến 15 chữ số.")
        return value

    @field_validator("address")
    @classmethod
    def address_is_complete(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not is_complete_address(value):
            raise ValueError("Địa chỉ giao hàng cần cụ thể hơn (ví dụ số nhà/tòa nhà, xã/phường, quận/huyện, tỉnh/thành).")
        return value


class OrderItemOut(StrictSchema):
    sku: str
    product_name: str
    color: str | None
    size: str | None
    quantity: int
    unit_price: int
    line_total: int


class OrderOut(StrictSchema):
    id: str
    status: str
    customer_name: str
    phone: str
    address: str
    items: list[OrderItemOut]
    total_amount: int
    created_at: datetime


class CitationOut(StrictSchema):
    chunk_id: str
    doc_id: str
    source: str
    version: str
    title: str | None = None
    section: str | None = None
    access_level: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    excerpt: str | None = None


class KnowledgeOutputContract(StrictSchema):
    status: Literal["answered", "insufficient_evidence", "access_denied", "handoff", "error"]
    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    missing_information: str = ""
    retrieval_debug: list[dict[str, Any]] = Field(default_factory=list)
    role_used: Literal["customer", "staff", "admin"] = "customer"
    index_version: str = "1.0"


class KnowledgeQueryRequest(StrictSchema):
    query: str = Field(min_length=0, max_length=2000)
    role: Literal["customer", "staff", "admin"] = "customer"
    top_k: int = Field(default=5, ge=1, le=10)


class ChatRequest(StrictSchema):
    message: str = Field(min_length=1, max_length=2000)
    order_id: str | None = Field(default=None, max_length=36)
    role: Literal["customer", "staff", "admin"] = "customer"

    @field_validator("order_id")
    @classmethod
    def valid_order_id_prefix(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        cleaned = value.strip().lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F-]{8,36}", cleaned):
            raise ValueError("Mã đơn hàng không hợp lệ.")
        return cleaned


class ReindexRequest(StrictSchema):
    target_version: Literal["1.0", "1.1"] = "1.1"
    role: Literal["customer", "staff", "admin"] = "customer"
    reason: str | None = Field(default="Cập nhật chính sách nghiệp vụ", max_length=300)


class RollbackRequest(StrictSchema):
    role: Literal["customer", "staff", "admin"] = "customer"
    target_version: Literal["1.0", "1.1"] = "1.0"


class ExtractedVariant(StrictSchema):
    color: str | None = None
    size: str | None = None


class ExtractedItem(StrictSchema):
    requested_product: str | None = None
    sku: str | None = None
    variant: ExtractedVariant = Field(default_factory=ExtractedVariant)
    quantity: int | None = Field(default=None, ge=1, le=100)


class ExtractedCustomer(StrictSchema):
    name: str | None = None
    phone: str | None = None
    address: str | None = None


class ExtractionResult(StrictSchema):
    intent: Literal[
        "create_order",
        "check_stock",
        "check_price",
        "update_order",
        "knowledge_query",
        "mixed_query",
        "unknown_or_handoff",
    ]
    confidence: Literal["low", "medium", "high"] = "medium"
    items: list[ExtractedItem] = Field(default_factory=list, max_length=20)
    customer: ExtractedCustomer = Field(default_factory=ExtractedCustomer)
    missing_information: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    evidence: list[str] = Field(default_factory=list, max_length=5)
    update_quantity: int | None = Field(default=None, ge=1, le=100)


class ChatResponse(StrictSchema):
    intent: str
    route: str
    response: str
    extracted: dict
    order: OrderOut | None = None
    rag_status: str | None = None
    citations: list[CitationOut] = Field(default_factory=list)
    missing_information: str = ""
    role: str = "customer"
    index_version: str | None = None
