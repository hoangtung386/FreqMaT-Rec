# Tài liệu

Đọc theo thứ tự này khi mới vào dự án.

| Thứ tự | File | Nội dung |
|---|---|---|
| 1 | [../README.md](../README.md) | Cài đặt, chạy nhanh, cấu trúc thư mục, quy ước phát triển |
| 2 | [architecture.md](architecture.md) | Kiến trúc FreqMaT hiện tại và vị trí từng thành phần trong code |
| 3 | [datasets.md](datasets.md) | 13 bộ dữ liệu, cách tạo, giới hạn cần ghi trong bài báo |
| 4 | [experiments.md](experiments.md) | Giao thức đánh giá (leave-one-out, full ranking), cách chạy, ablation |
| 5 | [server_run.md](server_run.md) | Hướng dẫn chạy 13 dataset trên server, quy tắc báo cáo |

## research/ (ghi chú nghiên cứu, không phải tài liệu vận hành)

Đây là các ghi chú thiết kế và tổng hợp bài báo. Chúng có thể chứa dự đoán chưa kiểm chứng, nên không dùng làm nguồn số liệu mà chưa đối chiếu lại với PDF trong `references/`.

- [research/paper-ideas.md](research/paper-ideas.md): đánh giá ý tưởng từ 10 bài trong `references/`.
- [research/architecture-redesign.md](research/architecture-redesign.md): thiết kế thi công cho các công tắc kiến trúc (`osc`, `use_local`, `mamba_flip`, ...).
- [research/loss_function_design.md](research/loss_function_design.md): tổng hợp hàm mất mát của các bài tham khảo.

## Lệnh thường dùng

```bash
make test      # pytest
make lint      # ruff check + format --check
make format    # tự sửa format và các lỗi lint sửa được
```
