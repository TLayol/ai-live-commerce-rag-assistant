# Tài liệu Quản trị Nội bộ: Khung lương thưởng, Cấu hình ưu đãi VIP và Quản lý RAG Index (DOC-ADM-GOVERNANCE)

- **Document ID**: DOC-ADM-GOVERNANCE
- **Source**: data_config/documents/12_admin_governance_and_hr.md
- **Author**: LiveCart Executive & System Admin
- **Version**: 1.0
- **Access Level**: admin

## 1. Chính sách nhân sự và khung lương thưởng đội vận hành Live Commerce (Mật - Chỉ Admin)

Quy định chế độ đãi ngộ nội bộ áp dụng cho nhân sự vận hành LiveCart (tài liệu hạn chế cấp độ `admin`, nghiêm cấm tiết lộ cho `customer` và `staff`):
- **Lương cơ bản Hỗ trợ viên Live Commerce (Tier 1 Staff)**: **9.500.000 VND / tháng** cộng phụ cấp ca tối **1.200.000 VND / tháng**.
- **Lương cơ bản Trưởng ca vận hành (Shift Lead - Tier 2)**: **14.500.000 VND / tháng** cộng thưởng KPI chất lượng xử lý đơn **1.5% doanh thu thuần phiên live** khi tỷ lệ lỗi đơn dưới 0.5%.

## 2. Cấu hình ưu đãi nội bộ, biên lợi nhuận và hạn mức chiết khấu VIP (Mật - Chỉ Admin)

- **Biên lợi nhuận gộp mục tiêu (Target Gross Margin)**: Nhóm Thời trang (`apparel`) đạt **42%**, nhóm Ly sứ (`drinkware`) đạt **38%**, nhóm Thực phẩm (`grocery`) đạt **35%**, và nhóm Phụ kiện (`accessories`) đạt **45%**.
- **Cấu hình chương trình ưu đãi nội bộ (Internal Promo Tier)**: Chỉ Quản trị viên (`admin`) mới có quyền kích hoạt đợt chiết khấu đối tác B2B tối đa **15%** cho đơn hàng sỉ từ **50 sản phẩm trở lên** trên hệ thống ERP nội bộ. Trợ lý AI trên website tuyệt đối không được tự áp dụng chiết khấu này vào đơn nháp.

## 3. Quy trình Quản trị viên (`admin`) vận hành Re-index, Cache Invalidation và Rollback RAG

Khi có thay đổi chính sách nghiệp vụ (ví dụ nâng cấp chính sách đổi trả từ phiên bản `1.0` lên `1.1`):
1. **Kiểm tra trước khi nạp (Pre-ingestion Validation)**: Quản trị viên kiểm tra file manifest (`corpus_manifest_v1.1.json`), đảm bảo không thiếu file, không trùng `doc_id`, mã hóa UTF-8 hợp lệ và danh mục SKU trong tài liệu khớp với `data_config/seed_catalog.json`.
2. **Xây dựng Snapshot mới & Xóa Cache (Activate & Cache Invalidation)**: Khi kích hoạt index mới, hệ thống lưu bản chụp (snapshot) của index cũ, cập nhật `artifacts/index_manifest.json` sang version mới và **xóa toàn bộ bộ nhớ đệm truy vấn (query/retrieval cache)** để đảm bảo không còn câu trả lời nào dùng chính sách cũ.
3. **Cơ chế Khôi phục (Rollback)**: Nếu phát hiện sai lệch sau khi cập nhật, Quản trị viên sử dụng chức năng **Rollback Index** để khôi phục tức thì về snapshot ổn định trước đó và ghi nhận đầy đủ vào `audit_logs` (không lưu thông tin nhạy cảm hay PII).
