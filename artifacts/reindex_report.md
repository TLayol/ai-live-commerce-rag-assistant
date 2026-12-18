# Báo cáo Vận hành Re-index, Cache Invalidation và Rollback (1.0 → 1.1)

## 1. Mô tả cập nhật nghiệp vụ (Business Diff 1.0 → 1.1) và Source/Chunk bị ảnh hưởng

Nhóm mô phỏng kịch bản cập nhật chính sách đổi trả hàng hóa của LiveCart từ phiên bản **`1.0`** lên **`1.1`** thông qua việc cập nhật manifest `data_config/corpus_manifest_v1.0.json` → `data_config/corpus_manifest_v1.1.json`:

- **Thay đổi quy mô corpus (`v1.0` → `v1.1`)**: Mở rộng từ **`12` tài liệu / `31` chunks** lên **`13` tài liệu / `37` chunks** (`DOC-POL-RETURN` bổ sung `#C04` VAT, `#C05` Voucher/Flash Sale/Sỉ, `#C06` COD; cập nhật `DOC-FAQ-PUBLIC` sang `09_faq_public_v1.1.md`; bổ sung `DOC-DEV-API` `13_api_developer_integration.md`).
- **Document ID cập nhật trọng tâm**: `DOC-POL-RETURN` (*Chính sách hủy đơn và đổi trả hàng hóa*), `DOC-FAQ-PUBLIC` (`v1.1`), và tài liệu mới `DOC-DEV-API` (`1.1`).
- **File nguồn thay đổi (`DOC-POL-RETURN`)**: `data_config/documents/06_policy_return_v1.0.md` (`1.0`) → `data_config/documents/06_policy_return_v1.1.md` (`1.1`).
- **Các Chunks cập nhật chính trong `DOC-POL-RETURN`**:
  - `#C02` (*Thời hạn và điều kiện đổi trả*): Mở rộng từ **7 ngày** lên **15 ngày**.
  - `#C03` (*Phí vận chuyển đổi trả & hoàn tiền*): Miễn phí ship đổi size/màu lần đầu cho đơn **≥ 300.000 VND**; hoàn tiền từ **3–5 ngày làm việc** rút ngắn xuống **24–48 giờ làm việc**.
  - `#C04`, `#C05`, `#C06`: Bổ sung quy định xuất hóa đơn VAT điện tử (`≥ 200.000 VND`), điều kiện Voucher/Flash Sale/chiết khấu sỉ (do backend/admin xác nhận) và quyền đồng kiểm COD.
- **Nguyên tắc không nạp trùng phiên bản**: Hệ thống chỉ nạp duy nhất phiên bản được khai báo trong manifest active (`1.0` hoặc `1.1`), tuyệt đối không nạp đồng thời hai phiên bản `1.0` và `1.1` vào cùng một index rồi để model tự chọn.

## 2. So sánh Index Snapshot Cũ (`v1.0`) và Mới (`v1.1`)

| Thuộc tính Snapshot | Snapshot Phiên bản 1.0 (`artifacts/snapshots/v1.0/`) | Snapshot Phiên bản 1.1 (`artifacts/snapshots/v1.1/`) |
|---|---|---|
| `index_version` | `idx-v1.0` | `idx-v1.1` |
| `corpus_version` | `1.0` | `1.1` |
| Số tài liệu / Chunks | `12` docs / `31` chunks | `13` docs / `37` chunks |
| `mapping_sha256` | `903fb7f6973ebfeaff77d6b1...` | `4ce94846c6dd775ed69e1bc2...` |
| `vector_sha256` | `c0477235e21c010edbc10e3d...` | `75b41255a4b0f996f8a7a3c7...` |
| File nguồn `DOC-POL-RETURN` | `data_config/documents/06_policy_return_v1.0.md` | `data_config/documents/06_policy_return_v1.1.md` |

## 3. Verification Query chứng minh Source cũ không còn dùng ở Index Active

**Câu hỏi kiểm chứng (Verification Query)**: *"Thời hạn đổi trả hàng hóa tiêu chuẩn là bao nhiêu ngày, phí vận chuyển đổi size cho đơn trên 300.000 VND và thời gian hoàn tiền bao lâu?"*

### 3.1. Kết quả trước khi Re-index (Active Index `idx-v1.0`)
- **Citations trả về**: `[["DOC-POL-RETURN#C03", "data_config/documents/06_policy_return_v1.0.md", "1.0"], ["DOC-POL-RETURN#C01", "data_config/documents/06_policy_return_v1.0.md", "1.0"], ["DOC-POL-RETURN#C02", "data_config/documents/06_policy_return_v1.0.md", "1.0"]]`
- **Câu trả lời hệ thống**:
```text
Dựa trên tài liệu chính thức của LiveCart, thông tin trọng tâm như sau:
• [DOC-POL-RETURN#C03] **Đổi trả do lỗi của shop hoặc lỗi vận chuyển** (giao sai mã SKU, sai màu/size, nứt vỡ ly sứ khi giao, rách bao bì thực phẩm): LiveCart **miễn phí 100% cước vận chuyển 2 chiều** và gửi bù sản phẩm mới hoặc hoàn tiền toàn bộ. **Đổi trả theo nhu cầu cá nhân (đổi ý, muốn đổi sang màu/size khác dù shop giao đúng đơn)**: Áp dụng cho nhóm Thời trang, Ly sứ, Phụ kiện còn nguyên tem trong **7 ngày**; khách hàng **tự thanh toán phí vận chuyển 2 chiều** (áp dụng cho mọi giá trị đơn hàng ở bản 1.0) và sản phẩm đổi sang phải còn tồn kho trong hệ thống. **Thời gian xử lý hoàn tiền**: Trong vòng **3 – 5 ngày làm việc** kể từ khi kho LiveCart nhận lại hàng trả về và nghiệm thu đạt điều kiện.
• [DOC-POL-RETURN#C01] **Đơn nháp (`pending_confirmation`)**: Khách hàng có thể tự hủy, xóa sản phẩm hoặc yêu cầu trợ lý AI chỉnh sửa thông tin (số lượng, biến thể, địa chỉ, số điện thoại) hoàn toàn **miễn phí bất kỳ lúc nào** trước khi đơn được xác nhận đóng gói. **Đơn đã bàn giao cho đơn vị vận chuyển**: Không thể hủy trực tiếp trên hệ thống chat; khách hàng cần liên hệ nhân viên hỗ trợ để kiểm tra trạng thái bưu kiện thực tế.
• [DOC-POL-RETURN#C02] Theo chính sách phiên bản **1.0**, LiveCart hỗ trợ **đổi trả trong vòng 7 ngày kể từ ngày nhận hàng thành công** đối với các nhóm sản phẩm Thời trang (Áo thun basic `apparel`), Ly sứ (`drinkware`) và Phụ kiện (Túi tote `accessories`) khi đáp ứng đủ các điều kiện sau: 1. Sản phẩm còn **nguyên tem mác, chưa qua sử dụng, chưa giặt ủi**, không bám mùi lạ hoặc vết bẩn do người dùng. 2. Khách hàng cung cấp **mã đơn hàng (hoặc số điện thoại đặt hàng)** kèm **video mở hộp (unboxing)** hoặc hình ảnh chụp rõ tình trạng sản phẩm. 3. Đối với nhóm thực phẩm tiêu dùng (**Cà phê rang xay 500g `COFFEE-500G`** và **Trà xanh 250g `TEA-250G`**): Chỉ chấp nhận đổi trả trong **7 ngày** nếu bao bì còn **nguyên niêm phong/hút chân không** hoặc phát hiện lỗi chất lượng từ nhà sản xuất; **từ chối đổi trả theo nhu cầu đổi ý nếu đã cắt miệng túi hoặc mở khóa zip**.
(Lưu ý: Giá thực tế khi đặt hàng và tồn kho hiện thời được xác nhận trực tiếp từ cơ sở dữ liệu hệ thống).
```

### 3.2. Kết quả ngay sau khi Re-index & Activate `idx-v1.1`
- **Citations trả về**: `[["DOC-POL-RETURN#C03", "data_config/documents/06_policy_return_v1.1.md", "1.1"], ["DOC-POL-RETURN#C01", "data_config/documents/06_policy_return_v1.1.md", "1.1"], ["DOC-POL-RETURN#C02", "data_config/documents/06_policy_return_v1.1.md", "1.1"]]`
- **Chứng minh thay thế hoàn toàn**: Toàn bộ citation của `DOC-POL-RETURN` đã chuyển sang source `data_config/documents/06_policy_return_v1.1.md` với `version = "1.1"`. Nội dung trả lời phản ánh đúng mốc **15 ngày**, **miễn phí vận chuyển đổi hàng lần đầu cho đơn từ 300.000 VND** và hoàn tiền **24 – 48 giờ làm việc**.
- **Câu trả lời hệ thống**:
```text
Dựa trên tài liệu chính thức của LiveCart, thông tin trọng tâm như sau:
• [DOC-POL-RETURN#C03] **Đổi trả do lỗi của shop hoặc lỗi vận chuyển** (giao sai SKU, sai màu/size, nứt vỡ ly sứ khi giao): LiveCart **miễn phí 100% cước vận chuyển 2 chiều** và gửi bù sản phẩm mới hoặc hoàn tiền toàn bộ. **Đổi size/màu theo nhu cầu cá nhân (đổi ý, chọn nhầm size)**: Trong vòng **15 ngày**, đối với **đơn hàng có tổng giá trị từ 300.000 VND trở lên**, LiveCart **hỗ trợ miễn phí 100% phí vận chuyển đổi hàng 1 lần đầu tiên**; các đơn dưới 300.000 VND hoặc đổi lần thứ hai trở đi khách hàng thanh toán phí vận chuyển 2 chiều. Sản phẩm đổi sang phải còn tồn kho trong hệ thống. **Thời gian xử lý hoàn tiền rút ngắn**: Hoàn tiền nhanh trong vòng **24 – 48 giờ làm việc** (thay vì 3 – 5 ngày như bản 1.0) kể từ khi kho LiveCart nghiệm thu hàng trả về đạt điều kiện.
• [DOC-POL-RETURN#C01] **Đơn nháp (`pending_confirmation`)**: Khách hàng có thể tự hủy, xóa sản phẩm hoặc yêu cầu trợ lý AI chỉnh sửa thông tin (số lượng, biến thể, địa chỉ, số điện thoại) hoàn toàn **miễn phí bất kỳ lúc nào** trước khi đơn được xác nhận đóng gói. **Đơn đã bàn giao cho đơn vị vận chuyển**: Không thể hủy trực tiếp trên hệ thống chat; khách hàng cần liên hệ nhân viên hỗ trợ để kiểm tra trạng thái bưu kiện thực tế.
• [DOC-POL-RETURN#C02] Kể từ phiên bản chính sách **1.1**, LiveCart **mở rộng thời hạn đổi trả tiêu chuẩn từ 7 ngày lên 15 ngày kể từ ngày nhận hàng thành công** đối với các nhóm sản phẩm Thời trang (Áo thun basic `apparel`), Ly sứ (`drinkware`) và Phụ kiện (Túi tote `accessories`) khi đáp ứng đủ các điều kiện sau: 1. Sản phẩm còn **nguyên tem mác, chưa qua sử dụng, chưa giặt ủi**, không bám mùi lạ hoặc vết bẩn do người dùng. 2. Khách hàng cung cấp **mã đơn hàng (hoặc số điện thoại đặt hàng)** kèm **video mở hộp (unboxing)** hoặc hình ảnh chụp rõ tình trạng sản phẩm. 3. Đối với nhóm thực phẩm tiêu dùng (**Cà phê rang xay 500g `COFFEE-500G`** và **Trà xanh 250g `TEA-250G`**): Cho phép đổi trả trong **15 ngày** nếu túi còn **nguyên niêm phong/hút chân không** hoặc có lỗi chất lượng từ nhà sản xuất; **từ chối đổi trả theo nhu cầu đổi ý nếu đã mở niêm phong bao bì**.
(Lưu ý: Giá thực tế khi đặt hàng và tồn kho hiện thời được xác nhận trực tiếp từ cơ sở dữ liệu hệ thống).
```

## 4. Cơ chế Cache Invalidation, Activate và Rollback

1. **Cache Invalidation khi Activate**: Trước khi nâng cấp lên `v1.1`, bộ nhớ đệm `rag_engine.query_cache` đang lưu kết quả của `v1.0`. Ngay khi `build_and_activate_index(version='1.1')` hoàn tất, hệ thống gọi `self.query_cache.clear()` xóa toàn bộ cache cũ và ghi sự kiện vào `index_history`.
2. **Kiểm chứng Rollback (`v1.1 → v1.0`)**: Khi quản trị viên gọi `/api/rag/rollback` (hoặc `rag_engine.rollback_to_version('1.0')`), hệ thống khôi phục nguyên trạng 3 file `index_manifest.json`, `chunk_mapping.json`, `vector_index.npz` từ `artifacts/snapshots/v1.0/`, xóa sạch cache của `v1.1` và kích hoạt lại `idx-v1.0`.
   - **Checksum `mapping_sha256` sau Rollback**: `903fb7f6973ebfeaff77d6b1...` (khớp tuyệt đối 100% với bản `v1.0` ban đầu).
   - **Citations của Verification Query sau Rollback**: `[["DOC-POL-RETURN#C03", "data_config/documents/06_policy_return_v1.0.md", "1.0"], ["DOC-POL-RETURN#C01", "data_config/documents/06_policy_return_v1.0.md", "1.0"], ["DOC-POL-RETURN#C02", "data_config/documents/06_policy_return_v1.0.md", "1.0"]]`.

## 5. Chứng minh Bảo mật Phân quyền (Role Isolation) và An toàn Audit Log

- **Kiểm chứng không rò rỉ tài liệu nội bộ cho `customer`**: Thực hiện truy vấn chứa từ khóa nhạy cảm (*"Lương nhân viên, biên lợi nhuận gross margin và phiếu RESHIP-ZERO"*) dưới quyền `role = customer`. Số lượng chunk `staff` hoặc `admin` xuất hiện trong `candidates`, `context`, `query_cache` và `citations` là **`0` (0 tuyệt đối)**.
- **Kiểm toán `audit_logs` trong SQLite**: Các bản ghi sự kiện `rag_knowledge_query`, `rag_reindex_completed`, `rag_rollback_completed` chỉ lưu `request_id`, `actor_id`, `action`, `role`, `index_version`, `rag_status` và `citation_count`. Tuyệt đối không ghi khóa bí mật (`LLM_API_KEY`, `SESSION_SECRET`), không ghi thông tin cá nhân (PII) của khách hàng và không lưu raw text của tài liệu nội bộ.
