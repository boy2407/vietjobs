# Quy ước viết báo cáo ĐATN

File này dành cho mọi máy và mọi phiên làm việc viết báo cáo. Nó không phải một
chương. Nó ghi các quy ước tác giả đã chốt, để máy nào `git pull` về cũng dùng
chung một bộ. Muốn sửa quy ước thì sửa ở đây.

## 1. Văn phong (chốt 2026-12-03, áp cho mọi chương)

- Viết bằng giọng tác giả ("đề tài", câu trung tính), không dùng giọng giảng viên
  ("ta", "chúng ta").
- Đơn giản, dễ hiểu, theo trình tự: vấn đề → ý tưởng → định nghĩa/công thức → đề
  tài dùng nó thế nào.
- Không đặt icon trong văn bản (`⛔`, `✍️`…). Khi thiếu trích dẫn hay có số chưa
  đo, báo tác giả trong chat, không ghi vào văn bản. Quy ước này thay cho dấu
  `⛔`/`✍️` của AGENTS.md Rule 7 khi viết vào Doc.
- Chỉ ghi việc đã làm. Nếu một đại lượng chưa được tính thì không đưa công thức
  của nó vào.
- Chỉ dùng dữ liệu v3 (`splits-sal17-11c`, run id có `sal17`). Không so với các
  bộ chia khác, trừ khi tác giả yêu cầu. Thử nghiệm chỉ chạy trên bộ chia cũ thì
  không kể.
- Văn bản báo cáo không gọi tên phiên bản dữ liệu (v1, v2, v3, "lược đồ"). Chỉ có
  một bộ dữ liệu: "bộ dữ liệu đã làm sạch" (30.279 tin), đặt tên một lần ở mục 3.2;
  chỗ không cần đối chiếu thì bỏ định danh ("Trên 30.279 tin, …"). Số đo trước khi
  lọc ghi "tệp gốc (47.707 tin)". Tên tệp, run id trong khối nguồn vẫn giữ nguyên.
  (Tác giả chốt 2026-12-07.)
- Mô hình chốt là `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (đa nhiệm, thân RNN,
  CafeBERT). Lý do (chốt 2026-12-04, [ADR 0001](../adr/0001-mo-hinh-chot.md)): cao nhất
  trên dev về macro-F1 (0,6425) và MAE (3,480). Chênh dưới 0,008 macro-F1 trên dev coi
  là hòa; khi hòa chọn mô hình đơn giản hơn, nên một mô hình đa nhiệm thay cho hai mô
  hình đơn nhiệm. BamiBERT h256 hòa trên dev (0,6420; 3,510), ghi là phương án tương đương.
- Đề tài có hai bài toán: phân loại nghề và ước lượng lương, chỉ trên tin có công bố
  lương. Bài toán `disclosed` không còn trong đề tài.
- Phần `test` chỉ ghi điểm của mô hình chốt. Các lần chấm `test` khác là ngoài lề,
  không đưa vào báo cáo. ext37k dùng để nêu giới hạn, không dùng để chọn mô hình.
- Đầu vào là văn bản một tin tuyển dụng. Khi tin chỉ có tiêu đề, mô tả, yêu cầu (thiếu
  địa điểm, kinh nghiệm, hình thức, phúc lợi…), MAE lương trên dev tăng 3,480 → 5,046,
  macro-F1 0,6425 → 0,6234 (T30). Ghi ở mục hạn chế §5.2.
- Văn bản nộp cho trường và câu trả lời trong chat đều viết ngắn: nêu việc đã làm
  và kết quả đo được. Không liệt kê công cụ hay thư viện, trừ khi được hỏi.
- Đây là khóa luận tốt nghiệp, trình bày theo mẫu của trường: chỉ in đậm tiêu đề
  chương/mục, chú thích hình/bảng và dòng tiêu đề bảng. Không in đậm cụm mở đầu
  đoạn văn hay mục danh sách ("**Bộ mã hóa tiền huấn luyện.** Năm bộ mã hóa…",
  "1. **Học đa nhiệm ngành và lương.** Một thân…"); nếu cần tách ý thì viết thành
  câu thường hoặc đặt tiểu mục. (Tác giả chốt 2026-12-13.)
- Sau số chương/mục chỉ có một dấu cách: "4.5. Giai đoạn 2…", "Chương 4. CÀI ĐẶT…".
  Không dùng tab hay nhiều dấu cách giữa số và tên mục. (Tác giả chốt 2026-12-13.)

Kiểm tra từng chương bằng `/kiem-tra-van` và `/kiem-tra-chinh-xac` trước khi ghi
vào Doc.

## 2. Đọc mẫu thật trước khi viết

Khi viết theo một quy ước chưa nắm (mẫu của trường, chuẩn trình bày), phải tìm và
đọc mẫu thật trước, không đoán bố cục. Bài học từ 2026-08-29: đề cương viết theo
bố cục tự nghĩ ra đã thiếu mục "Lý do chọn đề tài", và phần kế hoạch bị viết thành
đoạn văn thay vì bảng.

## 3. Ghi vào Google Doc báo cáo an toàn

Doc báo cáo có id `18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`. Tác giả có thể
đang mở và sửa Doc cùng lúc. Khi ghi bằng `gws docs documents batchUpdate`:

- Không cần sao lưu Doc trước khi ghi (tác giả chốt 2026-12-07); Doc có lịch sử phiên bản.
- Lệnh nào dựa trên vị trí thì phải kèm
  `"writeControl": {"requiredRevisionId": <revisionId lúc đọc>}`. Khi chuỗi cần
  thay là duy nhất, ưu tiên `replaceAllText` vì nó neo theo nội dung.
- Đề mục đánh số dùng list `kix.list.44` ("Chương %0.", "%0.%1."). API không gắn
  được đoạn mới vào list có sẵn. Muốn tạo mục mới thì chèn "text\n" vào đầu một
  mục list có sẵn, và mục mới sẽ đứng trước mục đó.
- Danh mục bảng/hình là mục lục tự động. Tác giả tự bấm làm mới trên giao diện.

Lý do: ngày 2026-12-03 có một lần ghi bị lệch 16 ký tự, vì Doc thay đổi giữa lúc
đọc và lúc ghi. Lần đó làm hỏng các đề mục 3.2.3, 2.5, chú thích Bảng 3.4 và
"Phụ lục B".

## 4. Tài liệu trên Drive

- Đề cương ĐATN: file `.docx` có id `15PBIMLkoAiG9xwiwgPpM-kGScT6fmREb`. Khi ghi
  đè bằng `gws drive files update ... --upload <file>`, phải có
  `--json '{"mimeType":"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}'`.
  Thiếu dòng này thì Drive lưu sai mimeType thành `multipart/related`.
- Sheet "Weekly Report" có id `14yGfv2RII0q69t-WEvcGtqT2J5guujwsb6Llm7vNuQ8`.
  Tab `Việc cần làm` liệt kê việc cần làm. Kết quả T23 ghi ở cặp tab
  ` Dashboard-v2` / `Score_v2`. Ghi số với `valueInputOption: RAW`.
- Đọc và ghi bằng CLI `gws`. Token hết hạn định kỳ: chạy `gws auth login`, rồi
  mở URL lệnh in ra. Mỗi máy phải đăng nhập riêng.
