# SOP Nội bộ: Quy trình nhân viên xử lý khiếu nại, thiếu hàng và đổi trả (DOC-SOP-STAFF-RETURN)

- **Document ID**: DOC-SOP-STAFF-RETURN
- **Source**: data_config/documents/10_staff_sop_returns.md
- **Author**: LiveCart Operations Manager
- **Version**: 1.0
- **Access Level**: staff

## 1. Quy trình xác minh yêu cầu báo thiếu hàng và bể vỡ (Dành cho Staff)

Khi tiếp nhận ticket báo thiếu hàng hoặc bể vỡ từ khách hàng, nhân viên hỗ trợ (`staff`) thực hiện theo quy trình 4 bước:
1. Kiểm tra thời điểm giao hàng trên hệ thống vận đơn: Đảm bảo yêu cầu nằm trong khung **48 giờ** kể từ khi đơn hàng chuyển trạng thái hoàn tất giao.
2. Kiểm tra **video unboxing** của khách và đối chiếu với **trọng lượng xuất kho (dispatch weight)** trên phiếu cân điện tử tại kho (ví dụ: `COFFEE-500G` chuẩn ~520g cả bao bì, `MUG-WHT-350` chuẩn ~410g cả hộp chống sốc, `TSHIRT-*` chuẩn ~260g).
3. Nếu phát hiện chênh lệch cân nặng xuất kho hoặc lỗi đóng gói từ camera kho, nhân viên tạo **Phiếu xuất bù nội bộ (mã nghiệp vụ `RESHIP-ZERO`)** để gửi bù miễn phí cho khách trong vòng 24 giờ.
4. Nếu khách không có video mở hộp nhưng lịch sử mua hàng uy tín và giá trị hàng thiếu dưới **150.000 VND**, nhân viên `staff` được phép đề xuất **hỗ trợ thiện chí 1 lần** sau khi có xác nhận của Ca trưởng (Shift Lead).

## 2. Hạn mức phê duyệt đổi trả và hoàn tiền của Nhân viên hỗ trợ (`staff`)

- **Hạn mức tự phê duyệt của `staff`**: Nhân viên hỗ trợ được quyền phê duyệt trực tiếp các yêu cầu đổi trả/hoàn tiền đúng quy định có giá trị **tối đa 500.000 VND / đơn hàng**.
- **Trường hợp vượt hạn mức hoặc ngoại lệ**: Các đơn hàng có giá trị hoàn tiền **trên 500.000 VND**, hoặc khách hàng khiếu nại quá hạn 48 giờ nhưng do lỗi khách quan từ hãng vận chuyển, nhân viên `staff` phải chuyển cấp (**Escalate Level 2**) lên Quản trị viên vận hành (`admin`).
- **SLA phản hồi nội bộ**: Mọi ticket đổi trả hoặc báo thiếu hàng phải được nhân viên phản hồi kết quả xác minh bước đầu cho khách hàng trong vòng **4 giờ làm việc**.
