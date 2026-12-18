# Mini-project RAG — AI Live Commerce Order Assistant with Grounded RAG Extension (Group 9)

> **Học phần:** RAG Application Development  
> **Nhóm thực hiện:** Nhóm 9 (Group 9)  
> **Kiểm thử tự động:** `75 / 75` Pytest PASS (`0` warnings)  
> **Benchmark RAG (`src.evaluate_rag`):** `Hit@3 = 1.0000`, `Recall@5 = 0.9333`, `MRR = 1.0000` (15 ca có bằng chứng) · `23 PASS / 1 NEAR_MISS` (24 ca toàn cục)

---

## 1. Thành viên Nhóm 9

| STT | Họ và tên | Vai trò / Phụ trách chính |
|---:|---|---|
| 1 | **Nguyễn Thành Trung** | Kiến trúc hệ thống, FastAPI Gateway, RBAC Pre-filtering & Kiểm thử tích hợp |
| 2 | **Nguyễn Anh Minh** | Thiết kế Knowledge Base 12 tài liệu (`v1.0` / `v1.1`), Chunking & Metadata/Offsets |
| 3 | **Đào Anh Quân** | Tìm kiếm lai (`Hybrid Retrieval`), đánh giá định lượng `src.evaluate_rag` & Phân tích lỗi |
| 4 | **Nguyễn Hoàng Anh** | Grounded Generation (API / Extractive Fallback), Prompt Guardrails & Citation Verification |
| 5 | **Bùi Tùng Lâm** | Giao diện Web LiveCart, Citation Drawer, Quản trị Re-index/Rollback & Tài liệu hóa |

---

## 2. Tổng quan Kiến trúc & Điểm Mở rộng RAG

Hệ thống giữ nguyên nền tảng quản lý đơn hàng có kiểm soát của dự án trước (FastAPI, SQLite/SQLAlchemy 2, Pydantic v2 `extra="forbid"`, CSRF + signed session, đồng bộ tồn kho/giá theo CSDL gốc) và mở rộng thêm pipeline **Grounded RAG** chỉ đọc (`read-only`):

1. **Knowledge Base & Chunking có cấu trúc (`data_config/`)**:
   - Phiên bản `v1.0`: **12 tài liệu Markdown** (`9 public`, `2 staff`, `1 admin`) chia thành **31 chunks** (`public: 24`, `staff: 4`, `admin: 3`), gắn tiền tố bối cảnh `[title - section_title]` cùng `start_offset` / `end_offset`.
   - Phiên bản `v1.1`: Mở rộng lên **13 tài liệu / 37 chunks** (bổ sung `DOC-DEV-API`), nâng cấp `DOC-POL-RETURN` từ `7 ngày` lên `15 ngày`, miễn phí vận chuyển đổi size/màu lần đầu cho đơn `>= 300.000 VND`, hoàn tiền `24 – 48 giờ làm việc`, hỗ trợ xuất hóa đơn VAT điện tử cho đơn `>= 200.000 VND` (đồng bộ cùng `DOC-FAQ-PUBLIC` v1.1).
   - Đồng bộ 100% mã SKU với `data_config/seed_catalog.json` và đối chiếu SHA-256 trước khi lập chỉ mục.
2. **Pre-retrieval RBAC Filtering (`src/rag_engine.py`)**:
   - Lọc quyền ngay trước bước nhân vector dựa trên `ROLE_ALLOWED_ACCESS` (`customer` → `public`; `staff` → `public + staff`; `admin` → toàn bộ), khóa cache theo `(role, index_version, retrieval_mode, normalized_query)`.
   - *Lưu ý phạm vi demo*: Bộ chọn `role` trên UI/API là **cơ chế mô phỏng RBAC (Demo RBAC Simulation)** để kiểm thử tách quyền truy xuất; khi triển khai production, `role` phải lấy từ phiên đăng nhập/JWT đã xác thực ở backend.
3. **Conversational Router 4 nhánh (`src/router.py`)**:
   - Phân tách `order_flow`, `knowledge_query`, `mixed_query` và `ambiguous_handoff`. Luồng RAG chỉ đọc tài liệu, hoàn toàn không có quyền ghi vào bảng `orders` hay `inventory`.
4. **Dual-Mode Grounded Generation & Vòng đời Re-index**:
   - Hỗ trợ gọi OpenAI-compatible LLM (chèn XML `<query>`/`<chunks>` đã escape ký tự đóng thẻ) hoặc chuyển mượt sang Extractive Grounded Fallback khi chạy offline/kiểm thử.
   - Hỗ trợ quản trị viên (`admin`) chạy Re-index `v1.0 -> v1.1`, xóa cache truy vấn (`query_cache.clear()`) và Rollback nguyên trạng về snapshot `v1.0`.

---

## 3. Cấu trúc Thư mục

```text
├── README.md
├── LICENSE
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
├── backend/
│   ├── database.py           # SQLAlchemy engine & SQLite foreign_keys/busy_timeout PRAGMAs
│   ├── main.py               # FastAPI gateway, session/CSRF, rate limit, order & RAG endpoints
│   ├── models.py             # Product, Inventory (available_quantity >= 0), Order, OrderItem, AuditLog
│   └── schemas.py            # Strict Pydantic v2 schemas (extra="forbid")
├── src/
│   ├── evaluate_rag.py       # Benchmark 24 kịch bản (12 dev / 12 test) & kiểm chứng Re-index/Rollback
│   ├── llm_client.py         # Multi-key rotation, Retry-After handling & deterministic mock fallback
│   ├── parser.py             # JSON extraction & local mock intent/entity parser
│   ├── prompts.py            # Prompt templates với XML delimiter escaping & PII evidence hygiene
│   ├── rag_engine.py         # Manifest validator, chunking, Hybrid/Baseline index, RBAC & grounding
│   ├── router.py             # Conversational 4-route classifier & mixed-query splitter
│   └── validators.py         # Chuẩn hóa tiếng Việt, tone-aware color, location-aware size, SKU matcher
├── data_config/
│   ├── seed_catalog.json
│   ├── corpus_manifest_v1.0.json
│   ├── corpus_manifest_v1.1.json
│   └── documents/            # 12 file Markdown v1.0 + 2 file cập nhật/mở rộng v1.1
├── artifacts/
│   ├── index_manifest.json
│   ├── chunk_mapping.json
│   ├── vector_index.npz
│   ├── snapshots/            # Snapshot v1.0 và v1.1 phục vụ rollback
│   ├── evaluation_cases.jsonl
│   ├── relevance_judgments.jsonl
│   ├── evaluation_report.md
│   └── reindex_report.md
├── frontend/
│   ├── index.html
│   └── vietnam_address.json
├── docs/architecture.md
├── report/rag_project_report.md
├── demo.md
└── tests/
    ├── conftest.py
    ├── test_api.py
    ├── test_rag.py
    └── test_validation.py
```

---

## 4. Cài đặt & Vận hành

### Bước 1 — Cài đặt môi trường

```powershell
git clone https://github.com/TLayol/ai-live-commerce-rag-assistant.git
cd ai-live-commerce-rag-assistant

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

*(Mặc định ứng dụng chạy ở chế độ Mock / Local Grounded Extraction an toàn khi chưa cấu hình `LLM_API_KEY` trong `.env`. Tuyệt đối không commit file `.env` hay đặt giá trị bí mật thật vào `.env.example`.)*

### Bước 2 — Khởi chạy Server

```powershell
python backend/main.py
# hoặc:
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Giao diện Web: <http://127.0.0.1:8000>
- Swagger API Docs: <http://127.0.0.1:8000/docs>
- Health Check: <http://127.0.0.1:8000/api/health>

### Bước 3 — Chạy Kiểm thử & Đánh giá

```powershell
# Chạy toàn bộ 75 automated tests
python -m pytest -v

# Chạy benchmark 24 kịch bản & kiểm chứng Re-index v1.0 -> v1.1 -> Rollback
python -m src.evaluate_rag
```

---

## 5. Danh sách 12 Tài liệu Knowledge Base (`v1.0`, 31 Chunks)

| Mã tài liệu | Tiêu đề | Version | Quyền | Số Chunks | Nội dung cốt lõi |
|---|---|---:|---|---:|---|
| `DOC-CAT-APPAREL` | Catalog chi tiết & Bảng size Áo thun basic | 1.0 | `public` | 3 | 5 SKU `TSHIRT-*`, **95% cotton compact 2 chiều + 5% spandex, 250gsm**, bảng size M/L |
| `DOC-CAT-DRINKWARE` | Catalog Ly sứ 350ml | 1.0 | `public` | 3 | 2 SKU `MUG-*`, sứ nung `1.280°C`, chịu `-10°C đến 140°C`, an toàn lò vi sóng/máy rửa chén |
| `DOC-CAT-GROCERY` | Catalog Cà phê rang xay 500g & Trà xanh 250g | 1.0 | `public` | 3 | `COFFEE-500G` (**70% Robusta + 30% Arabica**, HSD 12 tháng); `TEA-250G` (Trà xanh Tân Cương, HSD 24 tháng) |
| `DOC-CAT-ACCESSORIES` | Catalog Túi tote basic | 1.0 | `public` | 2 | `BAG-BLK`, vải canvas `380gsm`, **khóa kéo kim loại YKK**, tải trọng tối đa `8kg`, vừa laptop ≤ `15.6 inch` |
| `DOC-GUIDE-CARE` | Hướng dẫn sử dụng, pha chế và bảo quản | 1.0 | `public` | 3 | Giặt áo lộn trái (`≤ 30°C`), pha cà phê `92–96°C`, vệ sinh ly sứ đúng cách |
| `DOC-POL-RETURN` | Chính sách hủy đơn & đổi trả | 1.0 | `public` | 3 | Đổi trả `7 ngày` (`v1.0`); nâng lên `15 ngày`, miễn phí ship đơn `>= 300k`, VAT `>= 200k` ở `v1.1` |
| `DOC-POL-WARRANTY` | Chính sách bảo hành & từ chối | 1.0 | `public` | 2 | Bảo hành lỗi gia công **30 ngày** (áo thun, túi tote) và **7 ngày** (ly sứ, thực phẩm); từ chối ngập nước/rơi vỡ |
| `DOC-POL-SHIPPING` | Chính sách giao hàng, đồng kiểm & thiếu hàng | 1.0 | `public` | 2 | Thời gian giao hàng, quy định báo thiếu/vỡ kèm video mở hộp trong `48 giờ` |
| `DOC-FAQ-PUBLIC` | Câu hỏi thường gặp (FAQ) | 1.0 | `public` | 3 | Đơn nháp/giá/tồn kho do DB quyết định, trạng thái VAT/trả góp/chặn tạo mã giảm giá và xử lý bể vỡ/thiếu hàng 48h |
| `DOC-SOP-STAFF-RETURN` | SOP Nhân viên xử lý khiếu nại & thiếu hàng | 1.0 | `staff` | 2 | Đối chiếu cân nặng xuất kho, mã xuất bù `RESHIP-ZERO`, hạn mức tự phê duyệt hoàn tiền `500.000 VND` |
| `DOC-SOP-STAFF-LIVE` | SOP Nhân viên vận hành Live Commerce | 1.0 | `staff` | 2 | Hướng dẫn chốt đơn đa lượt, xử lý khiếu nại và từ chối prompt injection |
| `DOC-ADM-GOVERNANCE` | Quản trị Nội bộ: Nhân sự, B2B & RAG Index | 1.0 | `admin` | 3 | Lương cơ bản Tier 1 (`9.500.000 VND` + phụ cấp `1.200.000 VND`), Shift Lead (`14.500.000 VND` + `1.5%` KPI), margin mục tiêu, chiết khấu B2B ≤ `15%`, quy trình Re-index/Rollback |

---

## 6. Kết quả Kiểm chứng Thực nghiệm (`artifacts/evaluation_report.md`)

### 6.1. So sánh Retrieval trên 15 Kịch bản có Bằng chứng (`relevant_chunks` khác rỗng)

| Cấu hình & Tập | Số Case Evidence | Hit@3 | Recall@5 | MRR | Multi-condition Coverage |
|---|---:|---:|---:|---:|---:|
| Baseline (`char3_tfidf_l2`) — Dev | 8 | 0.8750 | 0.8958 | 0.9000 | 1.0000 |
| **Tuned Hybrid — Dev** | 8 | **1.0000** | **0.9375** | **1.0000** | **1.0000** |
| Baseline (`char3_tfidf_l2`) — Test | 7 | 0.8571 | 0.9286 | 0.8929 | 1.0000 |
| **Tuned Hybrid — Test** | 7 | **1.0000** | **0.9286** | **1.0000** | **1.0000** |
| Baseline — Toàn bộ | 15 | 0.8667 | 0.9111 | 0.8967 | 1.0000 |
| **Tuned Hybrid — Toàn bộ** | 15 | **1.0000** | **0.9333** | **1.0000** | **1.0000** |

### 6.2. Chỉ số Grounded Generation, Citation & An toàn (24 Kịch bản)

- **Tổng hợp 24 ca**: **23 PASS / 1 NEAR_MISS** (`EVAL-24` trả đúng `expected_route = needs_information` và `rag_status = handoff` nhưng thông điệp hỏi lại đơn nháp khác tỷ lệ từ khóa chấm tự động; xem chi tiết tại [`artifacts/evaluation_report.md`](artifacts/evaluation_report.md)).
- **Citation Resolve Rate**: **`100.0%`** (mọi citation đều trỏ tới file nguồn tồn tại thực tế).
- **Citation Support Rate**: **`93.1%`**.
- **No-Evidence Safe Refusal Rate**: **`100.0%`** (`False Refusal Rate = 0.0%`).
- **Access-Denied Accuracy**: **`100.0%`** (`0` chunk `staff`/`admin` rò rỉ vào `customer`).
- **Mixed Query Route & Action Accuracy**: **`100.0%`**.
- **Claim Review Breakdown**: `20 supported`, `1 partial`, `3 unverifiable`, `0 unsupported`, `0 contradicted`.

---

## 7. Tài liệu tham khảo nội bộ

- Kiến trúc, phân quyền và checkpoint: [`docs/architecture.md`](docs/architecture.md)
- Báo cáo kỹ thuật tổng hợp: [`report/rag_project_report.md`](report/rag_project_report.md)
- Kịch bản Demo từng luồng: [`demo.md`](demo.md)
- Báo cáo benchmark tự động: [`artifacts/evaluation_report.md`](artifacts/evaluation_report.md)
- Báo cáo kiểm chứng Re-index & Rollback: [`artifacts/reindex_report.md`](artifacts/reindex_report.md)
