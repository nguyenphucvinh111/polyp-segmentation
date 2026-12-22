# PolypZero: dưới 1 triệu tham số, train từ đầu

**Trạng thái: chưa có kết quả trên tập test.** Tài liệu này ghi phân tích, các ứng viên, quy tắc chọn đặt trước và cách chạy.
Mở [notebook Colab](polypzero_colab.ipynb) và chạy lần lượt từng ô.
Hai notebook phụ: [chỉ train nốt bài thử `cross`](polypzero_cross_colab.ipynb) và [train chính thức `polypzero_c8_in` bằng `train.py`](polypzero_c8_in_colab.ipynb).
Ablation của `polypzero_c8_in` (các module, quy tắc đặt trước, cách train và phân tích): [POLYPZERO_ABLATION.md](POLYPZERO_ABLATION.md).

## 1. Vì sao các baseline train từ đầu học chậm

Mọi baseline dùng cùng quy trình: Adam, lr 1e-4, giảm 10 lần sau mỗi 50 epoch, không weight decay. Adam dịch mỗi trọng số một
đoạn gần bằng lr ở mỗi bước, bất kể trọng số lớn hay nhỏ. Trong khi đó, lớp tích chập đứng trước BatchNorm chỉ phụ thuộc **hướng**
của bộ trọng số. Vì vậy lớp nào khởi tạo càng lớn thì càng ít đổi hướng, tức là học càng ít. Sau T bước, dự đoán là

> cos(hướng sau train, hướng khởi tạo) ≈ 1 / √(1 + lr²·T / σ²), với σ là độ lệch chuẩn lúc khởi tạo.

Đo trên checkpoint của 10 mạng train từ đầu, 490 lớp tích chập: tương quan giữa công thức và giá trị đo là Pearson 0,908 và Spearman 0,861.

| Mạng | Dice val | cos theo công thức | cos đo được |
|---|---:|---:|---:|
| PIDNet-S | 0,909 | 0,84 | 0,85 |
| EDANet | 0,896 | 0,90 | 0,83 |
| CMUNeXt | 0,892 | 0,90 | 0,90 |
| U-Net | 0,891 | 0,64 | 0,60 |
| ENet | 0,884 | 0,96 | 0,93 |
| ESPNetv2 | 0,858 | 0,90 | 0,87 |
| PolypPID v2, khởi tạo ngẫu nhiên | 0,845 | 0,99 | 0,98 |
| EGE-UNet | 0,823 | 0,97 | 0,92 |
| Fast-SCNN | 0,821 | 0,96 | 0,95 |
| MALUNet | 0,619 | 1,00 | 0,99 |

cos gần 1 nghĩa là sau 100 epoch, bộ lọc vẫn gần như ngẫu nhiên. Mạng nào đổi hướng nhiều hơn thì Dice val thường cao hơn
(tương quan hạng 0,79). U-Net là ngoại lệ dễ thấy: đổi hướng nhiều nhất nhưng không đứng đầu.

**Hệ quả:** khởi tạo các trọng số này nhỏ hơn (σ = 0,003) thì cùng một quy trình train cho phép chúng học nhiều hơn.
Phép thử nhỏ với EDANet, giữ nguyên kiến trúc và lr 1e-4: Dice val 0,753 → **0,841**. Điều kiện: ảnh 128 px, 2.400 bước, 1 seed,
chỉ đổi khởi tạo ở các lớp có BatchNorm ngay sau. Đây là phép thử để kiểm tra lập luận, không phải kết quả để đưa vào bài báo.

## 2. Mạng train từ đầu kém ổn định nhất khi ảnh bị xoay hoặc lật

Đo trên 145 ảnh validation. "Khớp" là Dice giữa dự đoán trên ảnh gốc và trên ảnh đã biến đổi (đã đưa về vị trí cũ).

| Biến đổi | EDANet: khớp / Dice thấp nhất | PIDNet-S: khớp / Dice thấp nhất |
|---|---:|---:|
| Xoay 90°, lật | 0,915 / 0,857 | 0,920 / 0,875 |
| Đổi tỉ lệ | 0,925 / 0,876 | 0,934 / 0,900 |
| Dịch tối đa 16 px | 0,965 / 0,888 | 0,958 / 0,905 |
| Đổi màu | 0,968 / 0,885 | 0,977 / 0,907 |

Dice gốc là 0,896 và 0,909. Lấy trung bình dự đoán của mọi hướng chỉ tăng 0,001–0,002, nên ràng buộc xoay **chưa chắc** giúp Dice.
Một [benchmark](https://arxiv.org/abs/2412.09182) trên Kvasir-SEG cũng cho kết quả lẫn lộn: ở khoảng 0,5 triệu tham số, U-Net thường đạt
Dice 80,5 ± 2,5, nhóm D4 (xoay 90° và lật) 81,1 ± 3,6, nhóm C8 (bước 45°) 83,1 ± 2,9. Vì thế C8 chỉ là một trong bốn ứng viên.

## 3. Các ứng viên

Cùng một khung: stem ở độ phân giải gốc và 1/2, kim tự tháp 1/4 đến 1/32, decoder cộng, bốn đầu ra được giám sát như PraNet.
Mọi trọng số khởi tạo với σ = 0,003, đầu ra nhân 10 để có cùng bước học tương đối. Không có pretrain ở bất kỳ đâu.

| Tên | Cách dùng ngân sách tham số | Tham số | GMAC (352×352) |
|---|---|---:|---:|
| `polypzero_ind` | mỗi lớp một bộ lọc 3×3 riêng | 981.220 | 1,80 |
| `polypzero_lk` | 7×7 theo từng kênh + 1×1 | 895.636 | 1,68 |
| `polypzero_bank` | mọi bộ lọc 3×3 là tổ hợp của 8 mẫu dùng chung toàn mạng | 910.388 | 3,56 |
| `polypzero_c8` | mỗi bộ lọc 3×3 dùng ở 8 hướng, bước 45° | 873.844 | 4,85 |
| thêm `_in` | chuẩn hóa màu theo từng ảnh, bỏ qua viền đen | không đổi | không đổi |
| `edanet_eq` | **đối chứng**: EDANet đúng bản gốc (`edanet_orig`), cùng khởi tạo và hệ số đầu ra | 678.580 | 2,10 |

## 4. Quy tắc chọn, đặt trước khi có kết quả

`select_polypzero.py` train 10 mạng song song trên cùng luồng ảnh, đủ 100 epoch, dùng chính `Trainer`, optimizer, lịch lr, cách chia và
tăng cường dữ liệu của `train.py`. Để T4 chạy kịp có hai khác biệt nhỏ: ảnh train được thu cạnh ngắn về 352 px trước, và bản đồ
trọng số của loss chỉ tính một lần mỗi batch (giá trị loss không đổi, có test kiểm tra).

- `val`: train 1305 ảnh, chấm 145 ảnh validation như mọi baseline. `edanet` có trong danh sách để đối chiếu với 0,8964 đã biết.
- `cross`: train 900 ảnh Kvasir, chấm 550 ảnh ClinicDB trong TrainDataset, tức một bệnh viện mạng chưa từng thấy.
- Điểm = trung bình hai Dice, mỗi Dice lấy trung bình 10 epoch cuối. Kiểu tích chập có điểm trung bình cao nhất (qua hai bản có và
  không có `_in`) thắng. Chuẩn hóa ảnh chỉ được giữ nếu giúp trung bình trên cả bốn kiểu.

Tập test không được mở ở bước này. Sau đó model thắng được train bằng lệnh của các baseline:

```bash
python train.py --model polypzero_XXX --seeds 42 --no_periodic
```

## 5. Những điều cần nói rõ khi viết bài

1. **Khởi tạo nhỏ là một phần của model.** Theo công thức ở mục 1, nó tương đương tăng bước học tương đối. Reviewer có thể hỏi baseline
   sẽ ra sao nếu cũng được như vậy, nên cần báo cáo cả `edanet_eq`: phần hơn của PolypZero so với mẫu này mới là công của kiến trúc.
2. **PraNet trong bảng dùng pretrain ImageNet**, các baseline còn lại train từ đầu. Cần ghi rõ trong bảng.
3. Số tham số là số **học được**. Khi chạy, trọng số được trải ra thành khoảng 2,65 triệu (`bank`) hoặc 6,98 triệu (`c8`), nên phải báo cáo
   kèm FLOPs và tốc độ.
4. `c8` đối xứng chính xác với góc 90°, còn góc 45° chỉ gần đúng vì bộ lọc 3×3 được xoay theo vành điểm ảnh.
5. Một số baseline cũ trong repo không đúng bản gốc (EGE-UNet, NanoNet, ESPNetv2, PIDNet-S, EDANet, ENet). Bản đúng gốc có hậu tố
   `_orig`, xem `BASELINES_ORIG.md`. Từ nay `edanet_eq` dựng trên `edanet_orig`. Bước chọn model (`select_polypzero.py`) đã chạy với
   bản đối chứng cũ, nay mang tên `edanet_eq_v1` và vẫn được dùng ở bước đó để chạy lại ra đúng kết quả cũ.
6. Chưa tìm thấy bài nào dùng bank bộ lọc chung hoặc C8 3×3 cho phân đoạn polyp, nhưng mới tra ở mức nhanh. Cần tra kỹ trước khi viết "lần đầu".

## 6. Chạy lại phân tích

```bash
python experiments/polypzero_analysis.py motion edanet.pth unet.pth ...
python experiments/polypzero_analysis.py views edanet.pth pidnet_s.pth --data_root ./data
```

## 7. Nguồn liên quan

- Adam và tỉ lệ của trọng số: [Progressive GAN, mục 4.1](https://arxiv.org/abs/1710.10196) cân bằng tốc độ học bằng cách nhân tỉ lệ lúc chạy.
- Bước học hiệu dụng khi có BatchNorm: [1706.05350](https://arxiv.org/abs/1706.05350), [1803.01814](https://arxiv.org/abs/1803.01814), [AdamP](https://arxiv.org/abs/2006.08217).
- Dùng chung bộ lọc: [giữa các lớp](https://arxiv.org/abs/2210.14151), [KernelDNA](https://arxiv.org/abs/2503.23379), [giữa các độ giãn](https://arxiv.org/abs/1908.09443).
- Đối xứng xoay trong phân đoạn: [mô bệnh học](https://arxiv.org/abs/1807.00583), [da liễu](https://arxiv.org/abs/1807.02804), [benchmark có Kvasir-SEG](https://arxiv.org/abs/2412.09182).
