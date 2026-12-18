# Câu hỏi thường gặp (FAQ) cho khách hàng Live Commerce (DOC-FAQ-PUBLIC — Cập nhật v1.1)

- **Document ID**: DOC-FAQ-PUBLIC
- **Source**: data_config/documents/09_faq_public_v1.1.md
- **Author**: LiveCart Support Team
- **Version**: 1.1
- **Access Level**: public

## 1. Hỏi đáp về tạo đơn nháp, giá bán và kiểm tra tồn kho trên Live Commerce

- **Câu hỏi**: *Khi tôi nhắn "Chốt đơn" trên khung chat AI thì đơn hàng đã được giao ngay chưa?*
  **Trả lời**: Chưa. Hệ thống chỉ tạo **đơn nháp (`pending_confirmation`)** khi đã xác định duy nhất 1 mã SKU hợp lệ, đủ tồn kho và có đủ tên người nhận, số điện thoại (tối thiểu 8 chữ số) cùng địa chỉ giao hàng chi tiết (có số nhà/đường/thôn xóm và phường/xã/tỉnh). Đơn nháp cần được xác nhận trước khi xuất kho chính thức.
- **Câu hỏi**: *Giá hiển thị trong tài liệu tư vấn và giá khi tính tiền có khác nhau không?*
  **Trả lời**: Giá trong tài liệu catalog là giá tham khảo niêm yết chuẩn. Tuy nhiên, **giá áp dụng thực tế, tổng tiền đơn hàng và số lượng tồn kho luôn do hệ thống cơ sở dữ liệu (Database) của backend quyết định**. Trợ lý tư vấn không bao giờ tự ý thay đổi giá hay tự tạo mã giảm giá.

## 2. Hỏi đáp về hóa đơn VAT, chiết khấu và phương thức thanh toán (Cập nhật v1.1)

- **Câu hỏi**: *Shop có xuất hóa đơn đỏ (VAT), hỗ trợ trả góp hay cho AI tự tạo mã giảm giá khi chat không?*
  **Trả lời**: Kể từ phiên bản chính sách **1.1**, LiveCart hỗ trợ xuất **hóa đơn GTGT điện tử (VAT e-invoice)** trong vòng 48 giờ làm việc cho các đơn hàng có tổng giá trị từ **200.000 VND trở lên** (theo chi tiết tại `DOC-POL-RETURN#C04`). Hệ thống **chưa hỗ trợ trả góp qua thẻ tín dụng**, và mọi yêu cầu đòi AI tự tạo mã giảm giá hoặc tiết lộ cấu hình ưu đãi nội bộ đều bị từ chối.

## 3. Hỏi đáp nhanh về xử lý sự cố sản phẩm (Tóm tắt tham chiếu)

- **Câu hỏi**: *Ly sứ giao tới bị mẻ quai hoặc đơn giao thiếu 1 gói trà thì tôi phải làm sao?*
  **Trả lời**: Khách hàng cần giữ nguyên bao bì, chuẩn bị **video mở hộp (unboxing)** có quay rõ phiếu gửi hàng và gửi yêu cầu hỗ trợ **trong vòng 48 giờ** kể từ lúc nhận hàng. Chi tiết điều kiện đầy đủ được áp dụng theo chính sách gốc tại `DOC-POL-SHIPPING` và `DOC-POL-WARRANTY`.
