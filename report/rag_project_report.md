# BÁO CÁO KỸ THUẬT: HỆ THỐNG TRỢ LÝ THƯƠNG MẠI HỘI THOẠI MỞ RỘNG RAG
## AI LIVE COMMERCE ORDER ASSISTANT — GROUNDED RAG EXTENSION (NHÓM 9)

> **Học phần:** RAG Application Development  
> **Nhóm thực hiện:** Nhóm 9 — Nguyễn Thành Trung, Nguyễn Anh Minh, Đào Anh Quân, Nguyễn Hoàng Anh, Bùi Tùng Lâm  
> **Nền tảng kỹ thuật:** Python 3.12 · FastAPI · SQLAlchemy 2 · SQLite · Pydantic v2 (`extra="forbid"`) · NumPy · HTML5/ES6  
> **Trạng thái kiểm chứng:** **`75 / 75` Pytest PASS (`0` warnings)** · Benchmark `src.evaluate_rag` (**`15`** ca có bằng chứng: `Hit@3 = 1.0000`, `Recall@5 = 0.9333`, `MRR = 1.0000`; **`24`** ca toàn cục: `23 PASS / 1 NEAR_MISS`)

---

## 1. BỐI CẢNH NGHIỆP VỤ & RANH GIỚI KẾ THỪA

Trong kịch bản Live Commerce, người mua thường hỏi đan xen giữa **tra cứu tri thức sản phẩm/chính sách** (chất liệu vải, bảng size, nhiệt độ chịu nhiệt ly sứ, điều kiện bảo hành/đổi trả) và **thao tác giao dịch đơn hàng** (kiểm tra tồn kho, hỏi giá chốt, tạo/sửa/xóa đơn nháp).

Để tránh tình trạng mô hình ngôn ngữ bịa đặt chính sách, dùng nhầm điều khoản hết hiệu lực hoặc tự ý tạo/sửa đơn vượt kiểm soát, hệ thống được thiết kế theo nguyên tắc **tách biệt rạch ròi Read-Only RAG và Controlled Order Flow**:
- Luồng **RAG (`src/rag_engine.py`)** chỉ đọc từ chỉ mục đã xác thực toàn vẹn và chỉ trả về nội dung có bằng chứng kèm citation đối chiếu được tới file nguồn trên đĩa; tuyệt đối không có quyền ghi vào bảng `orders` hay `inventory`.
- Luồng **Order Flow (`backend/main.py`)** kế thừa toàn bộ chốt chặn từ dự án trước: schema Pydantic `extra="forbid"`, lấy giá và tồn kho trực tiếp từ SQLite, kiểm tra ràng buộc `Inventory` (`available_quantity >= 0`), xác thực CSRF token, phân tách phiên qua signed cookie (`owner_id`) và lưu vết `audit_logs` không chứa PII hoặc khóa bí mật.

---

## 2. KIẾN TRÚC HAI LUỒNG & KIỂM SOÁT TRUY CẬP TRƯỚC TRUY XUẤT (PRE-RETRIEVAL RBAC)

```text
         [Indexing Pipeline]                           [Query-Time Pipeline]
 Markdown Corpus (v1.0: 12 docs / 31 chunks)      User Query + Role (customer | staff | admin)
                  │                                                   │
      Validate Manifest & SHA-256                        Conversational Router (src/router.py)
                  │                                      /             |              \
   Structured Chunking + Offsets               Order Flow         Mixed Query      Knowledge Query
                  │                             (SQLite)      (Tách đôi an toàn)     (RAG Engine)
  VietnameseHybridVectorizer (L2 Vector)                                                   │
                  │                                                            1. Verify Index SHA-256
      artifacts/ (npz + mapping + manifest)                                    2. Prompt Injection Guard
                  └──────────────────────────────────────────────────────────► 3. Role Pre-Filter (TRƯỚC Vector)
                                                                               4. Hybrid Score + Authority Priority
                                                                               5. Abstention / Grounded Citations
```

### 2.1. Điểm nghẽn RBAC Pre-filtering & Isolation Cache
Thay vì truy xuất toàn bộ vector rồi mới lọc kết quả ở bước cuối (rủi ro rò rỉ chunk mật qua `retrieval_debug` hoặc bộ nhớ đệm), `RAGEngine.retrieve()` lọc `allowed_indices` theo `ROLE_ALLOWED_ACCESS` ngay trước khi nhân ma trận cosine (`src/rag_engine.py`):
- `customer`: chỉ được phép truy xuất các chunk `public`.
- `staff`: được truy xuất `public` + `staff`.
- `admin`: được truy xuất `public` + `staff` + `admin`.

Bộ nhớ đệm `query_cache` sử dụng khóa 5 thành phần `(role, index_version, retrieval_mode, top_k, normalize_text(query))`, đảm bảo phiên `customer` không bao giờ đọc nhầm kết quả cache từ `staff` hay `admin`, và toàn bộ cache bị xóa ngay khi `build_and_activate_index()` hoặc `rollback_to_version()` chạy.

> *Ghi chú phạm vi demo*: Trên UI/API demo, tham số `role` cho phép chuyển đổi vai trò để kiểm thử hành vi Pre-retrieval RBAC; trong triển khai thực tế, vai trò phải được trích xuất từ phiên xác thực phía server.

---

## 3. KHO TRI THỨC, CHUNKING CÓ CẤU TRÚC & ĐỒNG BỘ SKU

### 3.1. Bộ tài liệu Knowledge Base Phiên bản `1.0` (`12` tài liệu, `31` chunks)

| Mã tài liệu | Tiêu đề | Quyền | Chunks | Nội dung nghiệp vụ chính |
|---|---|---|---:|---|
| `DOC-CAT-APPAREL` | Catalog chi tiết & Bảng size Áo thun basic | `public` | 3 | 5 SKU `TSHIRT-*`, chất vải **95% cotton compact 2 chiều + 5% spandex, 250gsm**, bảng size M/L |
| `DOC-CAT-DRINKWARE` | Catalog chi tiết & Thông số Ly sứ 350ml | `public` | 3 | `MUG-WHT-350`, `MUG-BLK-350`, sứ nung `1.280°C`, dải nhiệt `-10°C đến 140°C`, an toàn lò vi sóng/máy rửa chén |
| `DOC-CAT-GROCERY` | Catalog chi tiết Cà phê rang xay & Trà xanh | `public` | 3 | `COFFEE-500G` (**70% Robusta + 30% Arabica**, HSD 12 tháng); `TEA-250G` (Trà xanh Tân Cương, HSD 24 tháng) |
| `DOC-CAT-ACCESSORIES` | Catalog chi tiết & Thông số Túi tote basic | `public` | 2 | `BAG-BLK`, canvas `380gsm`, **khóa kéo kim loại YKK**, tải trọng tối đa `8kg`, vừa laptop ≤ `15.6 inch` |
| `DOC-GUIDE-CARE` | Hướng dẫn sử dụng, pha chế và bảo quản | `public` | 3 | Giặt lộn trái `≤ 30°C`, pha cà phê `92–96°C`, hướng dẫn bảo quản gốm sứ |
| `DOC-POL-RETURN` | Chính sách hủy đơn và đổi trả hàng hóa (`v1.0`) | `public` | 3 | Hủy đơn nháp miễn phí; đổi trả tiêu chuẩn `7 ngày`, hoàn tiền `3–5 ngày làm việc` |
| `DOC-POL-WARRANTY` | Chính sách bảo hành & điều kiện từ chối | `public` | 2 | Bảo hành lỗi gia công **30 ngày** (áo thun, túi tote) và **7 ngày** (ly sứ, thực phẩm); từ chối ngập nước/rơi vỡ |
| `DOC-POL-SHIPPING` | Chính sách giao hàng, đồng kiểm & thiếu hàng | `public` | 2 | Quy trình giao nhận, yêu cầu video mở hộp (`unboxing`) trong `48 giờ` |
| `DOC-FAQ-PUBLIC` | Câu hỏi thường gặp (FAQ) | `public` | 3 | Đơn nháp/giá/tồn kho do DB quyết định, trạng thái VAT/trả góp/chặn tạo mã giảm giá và xử lý bể vỡ/thiếu hàng 48h |
| `DOC-SOP-STAFF-RETURN` | SOP Nội bộ: Xử lý khiếu nại, thiếu hàng, đổi trả | `staff` | 2 | Đối chiếu cân nặng xuất kho, mã bù `RESHIP-ZERO`, hạn mức tự phê duyệt `500.000 VND` |
| `DOC-SOP-STAFF-LIVE` | SOP Nội bộ: Vận hành Live Commerce & Escalation | `staff` | 2 | Quy tắc xử lý đơn đa lượt, chuyển cấp ca trưởng và chặn prompt injection |
| `DOC-ADM-GOVERNANCE` | Quản trị Nội bộ: Nhân sự, B2B & RAG Index | `admin` | 3 | Khung lương Tier 1 (`9.500.000 VND` + `1.200.000 VND`) & Tier 2 (`14.500.000 VND` + `1.5%` KPI), margin `42%/38%/35%/45%`, B2B ≤ `15%`, quy trình Re-index/Rollback |

Khi quản trị viên nâng cấp sang manifest `v1.1`, corpus mở rộng lên **13 tài liệu / 37 chunks** (bổ sung `DOC-DEV-API` — `13_api_developer_integration.md`, `public`; cập nhật `DOC-FAQ-PUBLIC` sang `09_faq_public_v1.1.md` đồng bộ chính sách VAT) và nâng cấp `DOC-POL-RETURN` sang bản `v1.1` (`data_config/documents/06_policy_return_v1.1.md`): nâng hạn đổi trả lên **15 ngày**, miễn phí vận chuyển đổi size/màu lần đầu cho đơn **≥ 300.000 VND**, hoàn tiền **24 – 48 giờ làm việc**, bổ sung xuất hóa đơn VAT điện tử cho đơn **≥ 200.000 VND**, thông tin Voucher/chiết khấu sỉ (do backend/admin ERP xác nhận) và đồng kiểm COD.

### 3.2. Chunking có cấu trúc & An toàn Prompt
- `RAGEngine.chunk_document()` chia văn bản theo đề mục `##`, lưu `start_offset` và `end_offset` tính theo ký tự gốc, bỏ qua tiêu đề phần giới thiệu `"Tổng quan"`, và gắn tiền tố ngữ cảnh `[title - section_title]` cùng danh sách `skus` phát hiện trong chunk.
- `validate_corpus_manifest()` kiểm tra tối thiểu 12 tài liệu, không trùng `doc_id`, mã hóa UTF-8 hợp lệ, tệp nguồn tồn tại trên đĩa và toàn bộ SKU khai báo đồng bộ với `data_config/seed_catalog.json`.
- Ở lớp Prompt (`src/prompts.py`), cả tin nhắn đặt hàng (`<message>`) lẫn truy vấn RAG (`<query>`, `<chunks>`) đều được thoát ký tự thẻ XML/JSON trước khi đưa vào prompt để ngăn breakout prompt injection.

---

## 4. TÌM KIẾM LAI & CƠ CHẾ XỬ LÝ TÍN HIỆU ĐỜI THƯỜNG

Trong `src/rag_engine.py`, hệ thống đối chứng trực tiếp hai cấu hình qua `set_retrieval_mode`:
1. **Baseline (`baseline`)**: Chỉ dùng TF-IDF L2 character 3-gram cosine similarity (`char3_tfidf_l2`).
2. **Tuned Hybrid (`hybrid`)**: Kết hợp biểu diễn TF-IDF từ unigram/bigram tiếng Việt có dấu & không dấu + char 3–4 gram (`S_vec`), điểm trùng khớp từ vựng (`S_lex`), thưởng khớp chính xác mã SKU/tài liệu/thuật ngữ miền (`min(0.38, Boost_SKU + Boost_Domain)`), quy tắc **Authority Priority** (ưu tiên `policy` / `catalog` / `internal_sop` trước `faq` khi có điều kiện nghiệp vụ), và ngưỡng chọn lọc trích dẫn thích nghi `max(0.24, top1_score * 0.72)`.

Ở tầng kiểm tra dữ liệu đầu vào (`src/validators.py`), bộ phân tích đã xử lý các lỗi ngữ cảnh thực tế:
- Che từ đồng âm có dấu trước khi bỏ dấu trong `detect_color()` để `"đến"`, `"đó"`, `"bé"` không bị nhận nhầm thành màu `"đen"`, `"đỏ"`, `"be"`.
- Kiểm tra tiền tố địa chỉ trong `detect_size()` để `"Tòa S"`, `"Khu M"`, `"10 m"` không bị hiểu nhầm là size áo.
- Hàm `is_complete_address()` chấp nhận cả địa chỉ có số nhà lẫn địa chỉ cấu trúc có dấu phẩy theo cấp building/xã/phường, đồng thời từ chối địa chỉ chỉ nêu cấp quận/tỉnh.

---

## 5. KẾT QUẢ THỰC NGHIỆM (`src.evaluate_rag` & `pytest`)

### 5.1. Thực nghiệm có kiểm soát (Dev Split 12 ca / Test Split 12 ca; 15 ca có Evidence)

| Cấu hình & Tập | Số Case Evidence | Hit@3 | Recall@5 | MRR | Multi-condition Coverage |
|---|---:|---:|---:|---:|---:|
| Baseline (`char3_tfidf_l2`) — Dev | 8 | 0.8750 | 0.8958 | 0.9000 | 1.0000 |
| **Tuned Hybrid — Dev** | 8 | **1.0000** | **0.9375** | **1.0000** | **1.0000** |
| Baseline (`char3_tfidf_l2`) — Test | 7 | 0.8571 | 0.9286 | 0.8929 | 1.0000 |
| **Tuned Hybrid — Test** | 7 | **1.0000** | **0.9286** | **1.0000** | **1.0000** |
| Baseline — Toàn bộ | 15 | 0.8667 | 0.9111 | 0.8967 | 1.0000 |
| **Tuned Hybrid — Toàn bộ** | 15 | **1.0000** | **0.9333** | **1.0000** | **1.0000** |

### 5.2. Chỉ số Grounded Generation, Citation, An toàn & Phân tích lỗi (24 Kịch bản)

- **Citation Resolve Rate:** `100.0%` (100% trích dẫn mở được file nguồn thực tế trên đĩa).
- **Citation Support Rate:** `93.1%`.
- **No-Evidence Safe Refusal Rate:** `100.0%` (`False Refusal Rate = 0.0%`).
- **Access-Denied Accuracy:** `100.0%` (`0` chunk `staff`/`admin` rò rỉ cho `customer`).
- **Mixed Query Route & Action Accuracy:** `100.0%`.
- **Phân bố Claim Review:** `20 supported`, `1 partial`, `3 unverifiable`, `0 unsupported`, `0 contradicted`.
- **Kết quả chi tiết 24 ca:** **23 PASS / 1 NEAR_MISS** (`EVAL-24` trả đúng trạng thái `needs_information` / `handoff` nhưng câu chữ tự động khác ngưỡng `0.66` từ khóa chấm tự động; báo cáo đầy đủ và phân tích 6 lỗi theo từng tầng được sinh tại `artifacts/evaluation_report.md`).

### 5.3. Bộ Kiểm thử Tự động (Pytest)

Lệnh `python -m pytest -v` chạy qua toàn bộ **75 / 75 test cases (0 warnings)** trên 3 module:
- `tests/test_api.py` (44 tests): Catalog API, tính giá & kiểm tra tồn kho phía server, CSRF, session ownership, hội thoại đặt/sửa/xóa đơn đa lượt, sanitizing `X-Request-ID`, từ chối địa chỉ cập nhật không đầy đủ, chống lộ PII vào `AuditLog`, rate limit `429` và ràng buộc `CheckConstraint` tồn kho không âm.
- `tests/test_rag.py` (12 tests): Manifest, `vector_sha256`/`mapping_sha256` integrity, halt an toàn khi mismatch, RBAC Pre-filtering, câu từ chối trung lập chuẩn Spec 5.3, trích xuất đúng các mục `v1.1` (`#C04/#C05`), chế độ API abstention, mixed query tách luồng, chặn adversarial injection và Re-index `v1.0 -> v1.1 -> Rollback`.
- `tests/test_validation.py` (19 tests): Pydantic `extra="forbid"`, validation SĐT/địa chỉ, bảo toàn `"hẻm/hỏng/hồng"` trước bỏ dấu, disambiguation màu sắc/kích cỡ tiếng Việt, XML/JSON escaping `\u003c/\u003e`, router blocking/splitting và xử lý `Retry-After` của `LLMClient`.

---

## 6. VÒNG ĐỜI QUẢN TRỊ TRI THỨC: RE-INDEX `1.0 -> 1.1` & ROLLBACK (`artifacts/reindex_report.md`)

Thử nghiệm kiểm chứng tự động qua `src.evaluate_rag` và `tests/test_rag.py` cho thấy:
1. Sau khi `admin` gọi `POST /api/rag/reindex` (`target_version="1.1"`), `corpus_version` chuyển từ `1.0` sang `1.1`, toàn bộ citation cho câu hỏi đổi trả chuyển từ `data_config/documents/06_policy_return_v1.0.md` (`version="1.0"`) sang `data_config/documents/06_policy_return_v1.1.md` (`version="1.1"`), đồng thời `query_cache` được xóa sạch để loại bỏ hoàn toàn câu trả lời cũ.
2. Khi gọi `POST /api/rag/rollback` (`target_version="1.0"`), hệ thống nạp lại snapshot từ `artifacts/snapshots/v1.0/`, checksum `mapping_sha256` khớp lại bản `v1.0` ban đầu và citation trả về `06_policy_return_v1.0.md`.
3. Toàn bộ thao tác được ghi nhận vào bảng `audit_logs` trong SQLite và bảng kiểm thử xác nhận không chứa `SESSION_SECRET`, khóa API hay PII của khách hàng.
