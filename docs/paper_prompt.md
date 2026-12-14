# Prompt giao việc: viết bản draft paper (tiếng Việt) cho FreqMaT-Rec

> Dán toàn bộ nội dung từ dòng "BẮT ĐẦU PROMPT" đến hết file vào session Claude mới, mở trong thư mục gốc của dự án.

---

## BẮT ĐẦU PROMPT

Bạn là cộng sự viết bài báo khoa học cho dự án **FreqMaT-Rec** (mô hình khuyến nghị tuần tự "Frequency-aware Mamba-Transformer", chạy trên RecBole 1.2.0). Nhiệm vụ: **viết bản draft đầy đủ của bài báo bằng tiếng Việt có dấu**, dựa trên mã nguồn, cấu hình, kết quả thực nghiệm và tài liệu có trong thư mục này. Tác giả muốn nộp tạp chí khoảng Q2 (có thể Q3 nếu bằng chứng không đủ), nên bản draft phải **trung thực về bằng chứng** hơn là hấp dẫn.

Toàn bộ trả lời của bạn dùng tiếng Việt đầy đủ dấu. Thuật ngữ kỹ thuật, tên mô hình, tên biến giữ nguyên tiếng Anh.

### 1. Việc phải làm trước khi viết (đọc, không chạy huấn luyện)

Đọc theo thứ tự này, đọc thật, không đoán:

1. `docs/README.md`, `README.md`: bản đồ dự án.
2. `docs/architecture.md`, rồi mã trong `src/freqmat/models/` (`freqmat.py`, `modules/oscillator.py`, `modules/fusion.py`, `popularity.py`, `config.py`) và `configs/model/freqmat.yaml`. **Mô tả phương pháp trong bài phải đúng với mã**, không đúng với mô tả trong ghi chú nghiên cứu.
3. `docs/experiments.md`, `docs/datasets.md`, `configs/protocol.yaml`, `configs/dataset/*.yaml`: giao thức đánh giá, dataset, cấu hình đã chọn.
4. `src/freqmat/models/freq_baselines.py` (FMLP-Rec và BSARec tự cài lại), `scripts/run_baselines.py` (cách chạy và chọn baseline), `scripts/analyze_by_length.py`, `scripts/cost_table.py`, `scripts/make_final_tables.py`.
5. Số liệu trong `results/` (xem mục 3). Đây là nguồn sự thật của mọi con số.
6. `references/*.pdf` (10 bài): dùng cho Related Work và so sánh. **Mở PDF kiểm tra trước khi trích số hay nội dung.**
7. `docs/research/*.md`: ghi chú nghiên cứu, **có thể chứa dự đoán chưa kiểm chứng**. Dùng để lấy ý, không dùng làm nguồn số liệu.

Nếu số liệu tôi tóm tắt ở mục 3 mâu thuẫn với file trong `results/`, **file trong `results/` thắng**; hãy nêu rõ chỗ mâu thuẫn cho tác giả.

### 2. Giao thức thực nghiệm đã chốt (đã kiểm tra trong mã)

- RecBole 1.2.0, torch 2.6.0+cu124. Leave-one-out (`LS: valid_and_test`): mục cuối của mỗi user là test, mục áp chót là validation. **Full ranking** (xếp hạng trên toàn bộ item, không lấy mẫu âm), loại item đã xuất hiện trong lịch sử.
- Chọn checkpoint và siêu tham số **chỉ theo NDCG@10 trên validation**, không bao giờ theo test. Early stopping patience 10, tối đa 30 epoch (60 cho ml-1m, ml-20m_sub và cho mọi baseline). Seed 2024; thêm seed 2025, 2026 cho FreqMaT.
- Lọc 5-core, độ dài chuỗi tối đa 50 (ml-1m dùng 200). AdamW, lr 5e-4, cosine, warmup 500 bước, loss cross-entropy.
- 6 dataset có đủ baseline: Amazon Beauty, Toys and Games, Video Games, Sports and Outdoors, LastFM_sub, ml-1m. FreqMaT còn có kết quả trên tổng cộng 13 dataset (`results/full*.tsv`), nhưng **baseline chỉ chạy trên 6 dataset này**; không so sánh với baseline trên 7 dataset còn lại.
- 7 baseline: SASRec, GRU4Rec, LightSANs, BERT4Rec, FEARec (cả năm từ RecBole), **FMLP-Rec và BSARec (tự cài lại trên nền SASRec của RecBole, không phải mã của tác giả gốc)**. Mỗi baseline chạy hai cỡ (hidden 64/inner 256 và hidden 128/inner 512), SASRec thêm 4 cấu hình kiểu bài gốc (Adam lr 1e-3, không weight decay, không scheduler, dropout 0.2 hoặc 0.5); cấu hình có validation NDCG@10 cao nhất được báo cáo.
- Phân tích theo độ dài chuỗi và kiểm định thống kê: mã `scripts/analyze_by_length.py`; kiểm định ghép cặp **theo user** (bootstrap 95% CI và Wilcoxon signed-rank) giữa FreqMaT seed 2024 và từng baseline.

### 3. Kết quả đã có (ảnh chụp tại thời điểm viết prompt; kiểm tra lại với file)

**Bảng chính** (`results/final_comparison.tsv`; test NDCG@10; FreqMaT là trung bình 3 seed, các baseline chỉ có 1 seed):

| Dataset | SASRec | GRU4Rec | LightSANs | BERT4Rec | FEARec | FMLP-Rec | BSARec | FreqMaT |
|---|---|---|---|---|---|---|---|---|
| Beauty | 0.0413 | 0.0356 | **0.0461** | 0.0232 | 0.0425 | 0.0436 | 0.0430 | 0.0417 |
| Toys | 0.0442 | 0.0317 | **0.0519** | 0.0203 | 0.0436 | 0.0460 | 0.0460 | 0.0451 |
| Video Games | 0.0569 | 0.0554 | **0.0614** | 0.0390 | 0.0572 | 0.0557 | 0.0565 | 0.0598 |
| Sports | 0.0233 | 0.0179 | **0.0253** | 0.0096 | không có số | 0.0248 | 0.0245 | 0.0233 |
| LastFM | 0.0986 | 0.0947 | 0.1124 | 0.0696 | 0.1023 | 0.1150 | 0.1071 | **0.1156** |
| ml-1m | 0.1537 | 0.1498 | 0.1348 | 0.1487 | 0.1255 | 0.1336 | 0.1284 | **0.1659** |

Độ lệch chuẩn của FreqMaT giữa 3 seed: 0.0003–0.0004 (Amazon), 0.0011 (LastFM), 0.0022 (ml-1m).
FEARec trên Sports bị treo cố định ở epoch 0 (cả hai cỡ), không có số; ghi "N/A (không hoàn thành)", không điền số khác.

**Kiểm định theo user** (`results/significance.tsv`; hiệu NDCG@10 của FreqMaT trừ baseline):
- ml-1m: FreqMaT hơn mọi baseline có ý nghĩa; so với SASRec đã tune là +0.0116 (CI 95% +0.0065 đến +0.0168, p≈5e-6).
- LastFM: hơn SASRec, GRU4Rec, BERT4Rec, FEARec có ý nghĩa nhưng **không có ý nghĩa** so với LightSANs (p≈0.58), FMLP-Rec (p≈0.86), BSARec (p≈0.31).
- Amazon: **LightSANs hơn FreqMaT có ý nghĩa** trên Beauty, Toys, Sports (p rất nhỏ) và sát ngưỡng trên Video Games (p≈0.04); FMLP-Rec hơn trên Beauty (p≈0.004). FreqMaT ngang SASRec, FEARec trên phần lớn Amazon, hơn SASRec/FEARec/FMLP-Rec/BSARec trên Video Games.
- Lưu ý: đây là kiểm định trên người dùng của một seed, không phải kiểm định trên nhiều seed của baseline.

**Phân tích theo độ dài lịch sử** (`results/length_<dataset>.tsv`): trên ml-1m FreqMaT dẫn đầu ở cả ba nhóm độ dài; nhóm hơn 50 mục là nhóm có lợi thế tương đối lớn nhất (0.1413 so với SASRec 0.1297 và LightSANs 0.1121). Trên các dataset Amazon **không** có xu hướng rõ theo độ dài. LastFM gần như toàn chuỗi dài (969 trên 987 user), nên không chia nhóm được.

**Ablation** (`results/ablation_3seeds_LastFM_sub.tsv`, `results/ablation_3seeds_Amazon_Video_Games.tsv`; 3 seed, mean ± std):
- LastFM (full 0.1156 ± 0.0011): bỏ bộ lọc tần số (`wo_osc`) −0.0045, bỏ nhánh local −0.0045, bỏ extrapolation −0.0043 (lớn hơn nhiễu seed); bỏ pos_embedding, pop_debias −0.0024; head_mlp, attn −0.0019/−0.0018; mamba −0.0015 (xấp xỉ 1 độ lệch chuẩn, chưa chắc chắn). **`wo_flip` (+0.0017) và `osc_to_learned` (+0.0008) không kém hơn bản đầy đủ**: không được tuyên bố đây là đóng góp.
- Video Games (full 0.0601 ± 0.0005): mọi biến thể đều không tốt hơn bản đầy đủ nhưng chênh lệch nhỏ (−0.0002 đến −0.0020); mamba là thành phần ảnh hưởng nhiều nhất (−0.0020).
- Ablation Amazon Beauty (1 seed, `results/ablation_Amazon_Beauty.tsv`): mọi chênh lệch trong nhiễu (khoảng ±0.001); không dùng làm bằng chứng.

**Chi phí tính toán** (`results/cost.tsv`; hidden 64, đo trên GPU rảnh, một lượt đo): trên Beauty FreqMaT 931.174 tham số, 43,8 giây mỗi epoch, 0,40 GB bộ nhớ đỉnh; SASRec 877.824 tham số, 28,3 giây, 0,25 GB; LightSANs 39,1 giây; FEARec 45,3 giây. Trên LastFM: FreqMaT 109,6 giây mỗi epoch, SASRec 72,6 giây.

**Số công bố của các bài khác** (tham khảo, **khác tiền xử lý nên không so trực tiếp**, phải ở bảng riêng có chú thích): Beauty SASRec 0.0425 / HSR 0.0566; Video Games SASRec 0.0571 / HSR 0.0753; ml-1m SASRec 0.1687 / HSR 0.1907. SASRec tự chạy của ta thấp hơn số công bố ở ml-1m (0.1537 sau khi tune so với 0.1687), điều cần giải thích trong bài.

### 4. Quy tắc trung thực (bắt buộc)

1. **Không bịa số, không bịa trích dẫn.** Mọi con số lấy từ `results/` hoặc từ PDF trong `references/`. Số nào chưa kiểm được thì ghi `[CẦN KIỂM TRA]`. Tài liệu không có trong `references/` (ví dụ bài gốc của SASRec, BERT4Rec, Mamba, RecBole) chỉ trích khi chắc chắn thông tin; nếu không, đánh dấu `[CẦN KIỂM TRA TRÍCH DẪN]`.
2. **Không viết "vượt SOTA" chung chung.** Bằng chứng hiện tại chỉ cho phép: (a) thắng có ý nghĩa thống kê trên **ml-1m** (chuỗi dài); (b) **ngang** các baseline mạnh nhất trên LastFM; (c) **ngang hoặc kém** LightSANs trên các dataset Amazon chuỗi ngắn. Câu chuyện hợp lệ: "mạnh nhất ở chuỗi dài, ngang ở chuỗi ngắn". Nếu muốn nói điều mạnh hơn, hãy nêu bằng chứng còn thiếu thay vì tự nói.
3. **Nêu hạn chế thẳng thắn** trong mục Limitations: baseline chỉ 1 seed; ngân sách tinh chỉnh của FreqMaT (có lưới tìm kiếm trên validation) lớn hơn của baseline (hai cỡ, riêng SASRec có thêm 4 cấu hình); FMLP-Rec và BSARec là bản tự cài lại; chỉ 6 dataset có baseline, trong đó chỉ 2 dataset chuỗi dài; ablation chỉ trên 2 dataset; chỉ có ID item và timestamp (không thuộc tính, văn bản); FEARec trên Sports thất bại; một số thành phần (flip, bộ lọc học được) không chứng minh được đóng góp.
4. **Không so sánh bất lợi cho bài khác nếu không có chứng cứ**; không nghi ngờ số liệu của bài khác khi chưa có bằng chứng.
5. Mô tả phương pháp chỉ gồm điều có trong mã. Không mô tả một thành phần nếu mã đã tắt nó theo mặc định (kiểm `configs/model/freqmat.yaml` và `FreqMaTConfig`).
6. Không chạy huấn luyện, không đụng GPU. **Không dùng GPU 0 (thuộc người khác)**; việc của bạn là viết, không phải chạy. Nếu cần thêm số liệu, ghi vào danh sách "việc còn thiếu" thay vì tự chạy.
7. Không commit nếu tác giả chưa yêu cầu. Nếu được yêu cầu commit: không thêm dòng Co-Authored-By và không nhắc tên Claude trong thông điệp commit.

### 5. Cấu trúc bản draft

Viết thành một file `paper/draft_vi.md` (tạo thư mục nếu cần), gồm:

1. Tiêu đề (đề xuất 2–3 phương án), tóm tắt (150–200 từ), từ khóa.
2. Giới thiệu: bối cảnh khuyến nghị tuần tự, động cơ (hiện tượng làm mượt quá mức / suy giảm thông tin tần số trong chuỗi dài, kiểm tra với `src/freqmat/analysis/oversmoothing.py` và `docs/`), các đóng góp. **Chỉ liệt kê đóng góp mà bằng chứng ủng hộ**: (i) kiến trúc FreqMaT với bộ lọc tần số nhân quả, nhánh local và extrapolation; (ii) quy trình đánh giá công bằng, tái lập được (leave-one-out, full ranking, chọn theo validation, baseline tune cùng ngân sách đã nêu); (iii) ablation nhiều seed và phân tích theo độ dài chuỗi; (iv) phân tích chi phí.
3. Công trình liên quan (từ `references/` và các bài baseline): mô hình tuần tự (GRU4Rec, SASRec, BERT4Rec, LightSANs), mô hình miền tần số (FMLP-Rec, FEARec, BSARec, HSR), mô hình trạng thái (Mamba, SIGMA), các hướng khác trong `references/`.
4. Phương pháp: ký hiệu, từng khối (kèm công thức đúng với mã), hàm mất mát, debias độ phổ biến.
5. Thiết lập thực nghiệm: dataset (bảng thống kê lấy từ `docs/datasets.md`), giao thức, baseline và cách tinh chỉnh, chỉ số, chi tiết cài đặt.
6. Kết quả: RQ1 so sánh với baseline (bảng chính + kiểm định), RQ2 ablation, RQ3 phân tích theo độ dài chuỗi, RQ4 chi phí tính toán. Mỗi RQ kết thúc bằng kết luận **đúng bằng mức bằng chứng**.
7. Thảo luận và hạn chế (theo mục 4.3), hướng phát triển.
8. Kết luận.
9. Phụ lục: bảng đầy đủ, siêu tham số, cấu hình, bảng so sánh với số công bố (kèm chú thích khác tiền xử lý).
10. Cuối file: **danh sách "việc còn thiếu / rủi ro khi nộp"** (ví dụ: baseline trên dataset chuỗi dài ml-20m_sub, Yelp, Gowalla, Books; nhiều seed cho baseline; ablation thêm dataset; kiểm định trên nhiều seed; lý do SASRec thấp hơn số công bố).

Văn phong: học thuật, câu ngắn, không phóng đại, mỗi khẳng định gắn với bảng hoặc hình cụ thể. Bảng dùng Markdown; chỗ cần hình ghi `[HÌNH: ...]` kèm mô tả và file nguồn (ví dụ `scripts/plot_history.py`, `results/length_*.tsv`).

### 6. Cách báo cáo cuối cùng

Khi xong, báo ngắn gọn: file đã viết, các chỗ đánh dấu `[CẦN KIỂM TRA]`, các chỗ mâu thuẫn giữa prompt và `results/`, và 3 rủi ro lớn nhất mà reviewer có thể nêu.

## KẾT THÚC PROMPT
