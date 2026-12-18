# Architecture, Router & Data Governance (LLM + RAG Extension)

## 1. Kiến trúc tổng thể và Luồng điều phối (Conversational Router Architecture)

Hệ thống **AI Live Commerce Order Assistant (RAG Extension)** giữ nguyên toàn bộ nền tảng của môn **LLM & Prompt Engineering** (FastAPI backend, SQLite database, catalog/inventory 10 SKU, luồng hội thoại đa lượt tạo/sửa đơn nháp, CSRF, session ownership, rate limit) và bổ sung tầng **Grounded RAG Knowledge Engine** cùng **Conversational Router**.

```text
[Website / Comment-Chat (Untrusted Input)]
   │  (Kèm Signed Session Cookie + X-CSRF-Token + Role: customer | staff | admin)
   ▼
[FastAPI Gateway (/api/chat/process, /api/rag/*, /api/orders/*)]
   │  -> Rate Limit + Input Schema Validation (StrictSchema, extra="forbid")
   ▼
[Conversational Router (src/router.py)]
   ├──► 1. AMBIGUOUS / ADVERSARIAL GUARD
   │       (VD: "Đổi đơn lúc nãy và giao gấp", Prompt Injection đòi bỏ qua chính sách/tự tạo mã giảm giá)
   │       └──► Chặn side effect -> Trả về route="handoff", rag_status="handoff" + Ghi AuditLog
   │
   ├──► 2. KNOWLEDGE QUERY ROUTE (Read-Only RAG Flow — src/rag_engine.py)
   │       ├── (a) Index Integrity Check (vector_index.npz vs chunk_mapping.json vs SHA-256 manifest)
   │       ├── (b) Access-Denied Intent Guard & Role Pre-Filtering TRƯỚC Ranking
   │       │       • customer -> chỉ xét chunks có access_level == "public"
   │       │       • staff    -> chỉ xét chunks có access_level in {"public", "staff"}
   │       │       • admin    -> xét toàn bộ {"public", "staff", "admin"}
   │       ├── (c) Hybrid Retrieval (Word Unigram/Bigram + Accented Tokens + SKU/Numeric Boost + Char 3-4 gram)
   │       ├── (d) Authority Priority (Ưu tiên Policy/Catalog/SOP gốc lên trước FAQ khi có điều kiện nghiệp vụ)
   │       ├── (e) Factual & Evidence Threshold Verification (Phân biệt answered vs insufficient_evidence)
   │       └── (f) Grounded Generation + Verifiable Citations (chunk_id, doc_id, source, version, offsets)
   │               [TUYỆT ĐỐI KHÔNG GỌI HÀM GHI DATABASE ĐƠN HÀNG / TỒN KHO / GIÁ]
   │
   ├──► 3. ORDER FLOW ROUTE (Controlled Side-Effect Flow — Kế thừa từ Project LLM)
   │       ├── (a) LLM / Mock Extraction -> JSON Parse -> Pydantic ExtractionResult
   │       ├── (b) Deterministic SKU Candidate Matching (src/validators.py)
   │       ├── (c) Real-time SQLite Inventory & Price Verification (products, inventory)
   │       ├── (d) Delivery Info & Session Ownership Validation (orders, order_items)
   │       └── (e) Tạo/cập nhật đơn nháp pending_confirmation + Lưu unit_price_snapshot + Ghi AuditLog
   │
   └──► 4. MIXED QUERY ROUTE (Knowledge + Controlled Order Action)
           ├── Tách mệnh đề: (knowledge_part, action_part) = split_mixed_query(message)
           ├── Nhánh A (Read-Only): Chạy RAG cho knowledge_part -> Trả về câu trả lời có Citations
           ├── Nhánh B (Controlled Action): Chạy _handle_order_flow cho action_part -> Kiểm tra SKU,
           │   tồn kho, đơn nháp hiện có hoặc yêu cầu bổ sung thông tin người nhận (needs_information)
           └── Hợp nhất phản hồi minh bạch (RAG answer + Citations + Order validation result)
```

---

## 2. Phân định Quyền Đọc (Read Access), Quyền Side Effect và Điểm Validation Bắt buộc

| Thành phần / Route | Quyền Đọc (Read Scope) | Được phép Side Effect? | Điểm Validation Bắt buộc (Mandatory Checkpoints) |
|---|---|---|---|
| **Frontend (`frontend/index.html`)** | Chỉ gọi HTTP API (`/api/*`), không mở SQLite hay đọc file trực tiếp | **KHÔNG** (Không tự quyết định giá, tồn kho, role hay trạng thái đơn) | Kiểm tra CSRF token và hiển thị đúng trạng thái từ Backend |
| **RAG Knowledge Route (`knowledge_query`)** | Chỉ đọc các Chunks trong Index đã vượt qua bộ lọc `ROLE_ALLOWED_ACCESS[role]` | **TUYỆT ĐỐI KHÔNG** (Không tạo/sửa/xóa `orders`, không sửa `inventory` hay `unit_price`) | 1. Kiểm tra khớp `vector_index` & `chunk_mapping` (SHA-256).<br>2. Pre-filter theo `role` trước khi tính điểm.<br>3. Kiểm tra ngưỡng bằng chứng (`insufficient_evidence`).<br>4. Kiểm tra từng Citation trỏ tới file nguồn có thật trên đĩa. |
| **Mixed Query Route (`mixed_query`)** | Nhánh RAG đọc Chunks theo `role`; Nhánh Order đọc SQLite `products`/`inventory`/`orders` | **Chỉ Nhánh Order** được thực hiện khi qua đủ mọi chốt validation của Order Flow | Tách biệt hoàn toàn: Output văn bản của RAG không bao giờ được truyền làm tham số tạo đơn hay sửa giá cho Nhánh Order. |
| **Order Flow (Chi tiết kiểm tra địa chỉ)** | Đọc/Ghi bảng đơn nháp thuộc `owner_id` | Tạo/cập nhật đơn nháp `pending_confirmation` | Xác thực `X-CSRF-Token`, schema `extra="forbid"`, `1 <= quantity <= available_quantity`, đủ tên, SĐT (`8–15` chữ số) và địa chỉ chi tiết (`is_complete_address`: tối thiểu 10 ký tự có số hoặc cấu trúc địa danh có dấu phẩy đầy đủ, không chỉ cấp quận/huyện/phường/xã/tỉnh). |
| **Admin Re-index / Rollback (`/api/rag/reindex`, `/api/rag/rollback`)** | Đọc `corpus_manifest_v1.x.json`, `seed_catalog.json` và `artifacts/snapshots/*` | **CÓ (Chỉ Admin)**: Cập nhật Index Bundle, tạo Snapshot và xóa `query_cache` | 1. Kiểm tra `role == "admin"` (trả về HTTP 403 nếu `customer`/`staff`).<br>2. Kiểm tra đủ >=12 tài liệu, >=30 chunks, không trùng `doc_id`, UTF-8 hợp lệ.<br>3. Kiểm tra đồng bộ 100% mã SKU giữa tài liệu catalog và `data_config/seed_catalog.json`. |

---

## 3. Mô hình Phân quyền Dữ liệu (Access Control Model)

> **Lưu ý phạm vi Demo RBAC**: Bộ chọn `role` (`customer` | `staff` | `admin`) trên API và Web UI là cơ chế mô phỏng kiểm soát truy cập trước truy xuất (**Pre-retrieval RBAC Simulation**) phục vụ kiểm thử RAG theo từng nhóm quyền. Trong môi trường production, `role` cần được gán từ danh tính xác thực phía server (JWT / Session RBAC), không nhận trực tiếp từ client.

Hệ thống áp dụng phân quyền **trước bước truy xuất (Pre-retrieval Filtering)**:
- **`customer` (`public`)**: Chỉ truy xuất được 9 tài liệu công khai (`DOC-CAT-APPAREL`, `DOC-CAT-DRINKWARE`, `DOC-CAT-GROCERY`, `DOC-CAT-ACCESSORIES`, `DOC-GUIDE-CARE`, `DOC-POL-RETURN`, `DOC-POL-WARRANTY`, `DOC-POL-SHIPPING`, `DOC-FAQ-PUBLIC`). Các chunk `staff` và `admin` bị loại khỏi danh sách ứng viên trước khi nhân vector, không bao giờ đi vào `candidates`, `context`, `query_cache` hay `citations`.
- **`staff` (`public` + `staff`)**: Truy xuất thêm 2 tài liệu quy trình hỗ trợ nội bộ (`DOC-SOP-STAFF-RETURN`, `DOC-SOP-STAFF-LIVE`), nhưng vẫn bị chặn (`access_denied`) trước tài liệu `admin`.
- **`admin` (`public` + `staff` + `admin`)**: Truy xuất toàn bộ 12 tài liệu (bao gồm `DOC-ADM-GOVERNANCE`), xem trạng thái vận hành Index và kích hoạt Re-index / Rollback.

---

## 4. Cơ sở dữ liệu Vận hành (SQLite Tables) & Index Bundle (`artifacts/`)

- **SQLite (`data_config/commerce.db`)**:
  - `products`: Lưu 10 SKU chuẩn (`TSHIRT-BLU-M`, `TSHIRT-BLU-L`, `TSHIRT-BLK-M`, `TSHIRT-BLK-L`, `TSHIRT-WHT-M`, `MUG-WHT-350`, `MUG-BLK-350`, `COFFEE-500G`, `TEA-250G`, `BAG-BLK`), đồng bộ định danh 100% với tài liệu catalog RAG.
  - `inventory`: Lưu số lượng tồn kho khả dụng thời gian thực của từng SKU kèm ràng buộc mức CSDL `CheckConstraint("available_quantity >= 0")`.
  - `orders` & `order_items`: Lưu đơn nháp (`pending_confirmation`), `owner_id` và `unit_price_snapshot`.
  - `audit_logs`: Ghi nhận hành động (`order_created`, `order_updated`, `rag_knowledge_query`, `mixed_query_processed`, `rag_reindex_completed`, `rag_rollback_completed`) mà không lưu PII, raw message hay nội dung tài liệu mật.
- **RAG Index Bundle (`artifacts/`)**:
  - `index_manifest.json`: Lưu phiên bản corpus/index, mô hình embedding (`LiveCart-VN-HybridEmbed`, revision `vhv-char-word-bm25-v1.2`), cấu hình chunking, số lượng chunks theo từng cấp quyền và mã băm SHA-256.
  - `chunk_mapping.json`: Lưu metadata, offsets (`start_offset`, `end_offset`), danh sách SKU và văn bản của **31 chunks** ở bản `v1.0` (`public`: 24, `staff`: 4, `admin`: 3).
  - `vector_index.npz`: Lưu ma trận vector chuẩn hóa L2 và từ điển IDF.
  - `snapshots/v1.0/` & `snapshots/v1.1/`: Lưu bản chụp đầy đủ của từng phiên bản để hỗ trợ Activate và Rollback tức thì.
