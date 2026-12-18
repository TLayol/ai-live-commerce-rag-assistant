# Tài liệu kỹ thuật tích hợp API và Quản trị Tri thức RAG (DOC-DEV-API — Phiên bản 1.1)

- **Document ID**: DOC-DEV-API
- **Source**: data_config/documents/13_api_developer_integration.md
- **Author**: LiveCart Engineering & API Platform Team
- **Version**: 1.1
- **Access Level**: public

## 1. Hệ thống Web API và Endpoint dịch vụ Live Commerce

- **Endpoint xử lý hội thoại chính (`POST /api/chat/process`)**: Cổng giao tiếp hai luồng (Two-Tier Dispatcher) tiếp nhận payload `ChatRequest` gồm `message`, `order_id` (nếu đang chỉnh sửa đơn), `role` (`customer`, `staff`, `admin`). Hệ thống tự động phân loại 4 ngả rẽ nghiệp vụ: Giao dịch đơn hàng (`order_flow`), Hỏi đáp tri thức RAG (`knowledge_query`), Xử lý song song câu ghép (`mixed_query`), hoặc Bàn giao nhân viên khi mơ hồ/rủi ro (`ambiguous_handoff`).
- **Endpoint truy vấn tri thức RAG trực tiếp (`POST /api/rag/query`)**: Cho phép các ứng dụng vệ tinh hoặc chatbot đối tác tra cứu cơ sở tri thức chính sách và sản phẩm mà không cần qua luồng mua hàng. Hỗ trợ tham số `top_k` (mặc định 3) và trả về đối tượng `KnowledgeOutputContract` kèm mảng trích dẫn nguồn `citations`.
- **Endpoint kiểm tra sức khỏe dịch vụ (`GET /api/health`)**: Trả về trạng thái hoạt động của hệ thống (`ok` hoặc `degraded`), chế độ LLM đang kết nối (`api` với Google Gemini hoặc `mock` dự phòng), danh sách tài nguyên và tính toàn vẹn của tệp vector index.

## 2. API Quản trị Tri thức Re-index và Rollback không Downtime

- **Endpoint Re-index Nóng (`POST /api/rag/reindex`)**:
  - **Phân quyền bắt buộc**: Chỉ tài khoản có vai trò Quản trị viên (`role: "admin"`) mới được phép kích hoạt. Yêu cầu truyền `target_version` (ví dụ: `"1.1"`) và `reason` lý do cập nhật.
  - **Cơ chế vận hành**: Hệ thống nạp manifest mới, kiểm tra toàn vẹn UTF-8/SKU, phân mảnh có cấu trúc theo đề mục `##`, xây dựng ma trận vector TF-IDF (`VietnameseHybridVectorizer` — kết hợp unigram/bigram tiếng Việt, char n-gram 3–4 và điểm trùng khớp từ vựng/SKU), lưu snapshot độc lập và cập nhật index active kèm `query_cache.clear()` mà không cần khởi động lại server FastAPI.
- **Endpoint Hoàn tác Khẩn cấp Rollback (`POST /api/rag/rollback`)**:
  - Hỗ trợ Admin lập tức khôi phục hệ thống về phiên bản snapshot tri thức trước đó (`v1.0`) từ thư mục `artifacts/snapshots/`.
  - Tự động xóa sạch toàn bộ bộ nhớ đệm `query_cache.clear()` để ngăn chặn hiện tượng tri thức lỗi thời (Stale Knowledge).
- **Endpoint tra cứu trạng thái Index (`GET /api/rag/status`)**: Cung cấp thông tin phiên bản index đang chạy (`corpus_version`, `index_version`), tổng số lượng chunk hoạt động (`chunk_count`), thời điểm nạp và lịch sử các lần Re-index/Rollback gần nhất.

## 3. Quy chuẩn bảo mật API, CSRF Protection và Tích hợp Webhook

- **Bảo mật CSRF (Cross-Site Request Forgery)**: Mọi phương thức ghi dữ liệu (`POST`, `PUT`, `DELETE`) đều bắt buộc phải đính kèm Header `X-CSRF-Token` khớp với mã token được cấp trong phiên cookie `commerce_session`. Yêu cầu thiếu token hoặc token sai lệch sẽ bị từ chối với mã lỗi HTTP 403.
- **Giới hạn tốc độ truy cập (Rate Limiting)**: Hệ thống áp dụng thuật toán Sliding Window với cấu trúc hàng đợi hai đầu (`deque`), giới hạn tối đa **120 yêu cầu chat trong 60 giây** cho mỗi địa chỉ IP máy khách, phòng chống tấn công từ chối dịch vụ (DDoS) và cạn kiệt hạn mức API trong các phiên livestream triệu view.
- **Kiến trúc Webhook thông báo giao dịch**: Hỗ trợ đăng ký URL Webhook để nhận thông báo thời gian thực (JSON Payload) khi đơn hàng chuyển đổi trạng thái (từ `draft` sang `confirmed` hoặc `cancelled`), giúp đồng bộ tự động với hệ thống ERP kho vận và phần mềm in phiếu giao hàng.
