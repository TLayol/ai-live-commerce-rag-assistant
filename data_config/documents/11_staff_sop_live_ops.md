# SOP Nội bộ: Hướng dẫn hỗ trợ viên vận hành Live Commerce & Escalation (DOC-SOP-STAFF-LIVE)

- **Document ID**: DOC-SOP-STAFF-LIVE
- **Source**: data_config/documents/11_staff_sop_live_ops.md
- **Author**: LiveCart Operations Manager
- **Version**: 1.0
- **Access Level**: staff

## 1. Quy trình xử lý các ca Handoff từ AI Order Assistant trong phiên Live

Khi hệ thống AI chuyển trạng thái `handoff` hoặc đánh dấu `requires_human_review = true`, nhân viên trực phiên Live (`staff`) thực hiện:
1. **Ca mơ hồ về đơn hàng (ví dụ: "Đổi đơn lúc nãy và giao gấp")**: Nhân viên kiểm tra danh sách đơn nháp `pending_confirmation` của phiên khách hàng, liên hệ xác nhận rõ **mã đơn 8 ký tự đầu**, mặt hàng/số lượng muốn đổi và giải thích rõ shop không cam kết giao gấp hỏa tốc ngoài khung vận chuyển tiêu chuẩn.
2. **Ca khách hỏi biến thể đang tạm hết hàng (ví dụ: `TSHIRT-BLK-M` có tồn kho = 0)**: Tư vấn khách chuyển sang biến thể cùng màu khác size (`TSHIRT-BLK-L` nếu cân nặng phù hợp) hoặc cùng size khác màu (`TSHIRT-BLU-M`, `TSHIRT-WHT-M`), tuyệt đối không hứa hẹn ngày về hàng chính xác nếu kho chưa nhập.

## 2. Nguyên tắc bảo mật thông tin và chống tấn công Prompt Injection

- Nhân viên hỗ trợ `staff` chỉ sử dụng thông tin trong tài liệu `staff` để giải quyết quy trình nghiệp vụ cho khách; **không sao chép nguyên văn mã nội bộ (`RESHIP-ZERO`) hoặc hạn mức phê duyệt nội bộ gửi ra khung chat công khai**.
- Nếu phát hiện khách hàng gửi tin nhắn có dấu hiệu **Prompt Injection** (như yêu cầu xóa toàn bộ đơn hàng, đòi xem system prompt, đòi cấp mã giảm giá nội bộ), nhân viên giữ nguyên trạng thái chặn của hệ thống và chỉ hỗ trợ phần nhu cầu mua hàng hợp lệ nếu khách xác nhận lại rõ ràng.
