# Hướng dẫn sử dụng Dự án Anyf (RAG Pipeline)

Dự án này cho phép bạn chuyển đổi tài liệu Word (.docx) sang hệ thống tìm kiếm thông minh (RAG) sử dụng các mô hình Embedding hàng đầu từ **Google Gemini** hoặc **Voyage AI**. Hệ thống hỗ trợ tìm kiếm ngữ cảnh hóa (Contextualized Embeddings) giúp tăng độ chính xác vượt trội.

---

## 1. Các thành phần chính

Hệ thống bao gồm 2 phương án tùy chọn:

1.  **Phương án Google Gemini**: Ổn định, miễn phí (với hạn mức cao), cấu hình đơn giản.
2.  **Phương án Voyage AI**: Sử dụng **Contextualized Embeddings** (nhúng có ngữ cảnh), cho độ chính xác cao nhất đối với các tài liệu phức tạp.

---

## 2. Quy trình thực hiện (Workflow)

### Bước 1: Chuyển đổi Word sang JSONL
Chạy script để trích xuất văn bản từ file Word:
```powershell
python docx_to_jsonl.py
```
*Kết quả:* Tạo ra file `.jsonl` (chứa các block văn bản, bảng biểu, ảnh).

### Bước 2: Cắt nhỏ dữ liệu (Chunking)
Chia nhỏ dữ liệu để tối ưu hóa việc tìm kiếm:
```powershell
python jsonl_block_to_chunks.py
```
*Kết quả:* Tạo ra file `.chunks.jsonl`.

### Bước 3: Tạo Index FAISS (Chọn 1 trong 2 phương án)

#### Lựa chọn A: Sử dụng Gemini (Khuyên dùng cho người mới)
```powershell
python build_faiss_gemini.py
```
*Đặc điểm:* Sử dụng mô hình `text-embedding-004`. Rất nhanh và ổn định.

#### Lựa chọn B: Sử dụng Voyage AI (Tối ưu độ chính xác)
```powershell
python build_faiss_from_chunks.py
```
*Đặc điểm:* Sử dụng mô hình `voyage-context-3`. Script này sử dụng một bản client rút gọn (`voyage_lite.py`) để tránh các lỗi hệ thống trên Windows.
*Lưu ý:* Tài khoản Voyage AI miễn phí có hạn mức thấp (10K TPM), có thể bị lỗi nếu file quá lớn.

### Bước 4: Tìm kiếm thông tin
```powershell
python search.py
```
1. Chọn thư mục index vừa tạo ở Bước 3.
2. Nhập câu hỏi để bắt đầu tìm kiếm.
3. Hệ thống sẽ tự động nhận diện bạn đang dùng Gemini hay Voyage để xử lý.

---

## 3. Cấu hình API Key (.env)

Tạo file `.env` trong thư mục gốc của dự án với nội dung sau:
```env
GEMINI_API_KEY=AIzaSy... (Khóa của bạn)
VOYAGE_API_KEY=pa-Zmtox... (Khóa của bạn)
```

---

## 4. Cài đặt môi trường

Kích hoạt môi trường ảo và cài đặt thư viện:
```powershell
.\.venv\Scripts\activate
pip install google-generativeai faiss-cpu numpy tqdm python-docx requests python-dotenv
```

---

## 5. Các tập tin quan trọng

*   `voyage_lite.py`: Client tùy chỉnh để gọi Voyage API mà không cần cài đặt các thư viện nặng như `torch`.
*   `test_gemini.py`: Kiểm tra kết nối Gemini.
*   `search.py`: Giao diện tìm kiếm thông minh, hỗ trợ gộp kết quả và boost điểm theo tiêu đề mục.

---

## 6. Lưu ý
- **Lỗi DLL trên Windows**: Nếu gặp lỗi liên quan đến `torch` hoặc `transformers`, hãy yên tâm vì hệ thống đã được chuyển sang sử dụng `voyage_lite.py` sử dụng `requests` để tránh hoàn toàn lỗi này.
- **Tăng hạn mức Voyage**: Truy cập [Voyage AI Dashboard](https://dashboard.voyageai.com/) để nâng cấp nếu bạn cần index tài liệu lớn.
