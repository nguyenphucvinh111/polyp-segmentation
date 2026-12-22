# Baseline đúng bản gốc (`*_orig`)

Khi rà soát các baseline với code chính thức và bài báo, sáu mạng trong repo không đúng bản gốc. Bản đúng gốc được thêm dưới tên mới
có hậu tố `_orig`. File cũ không bị sửa code, chỉ thêm ghi chú và sửa trích dẫn, nên các kết quả đã train vẫn tái lập được.

## 1. Sáu mạng đã viết lại

Số tham số tính với 1 lớp đầu ra, trừ khi ghi khác. "GMac" đo bằng `torch.utils.flop_counter`.

| Tên mới | Bản cũ sai ở đâu | Bản mới theo | Kiểm tra với bài báo | Pretrain ở bản gốc / ở đây |
|---|---|---|---|---|
| `pidnet_s_orig` | `layer5` dùng BasicBlock thay vì Bottleneck, PAPPM nhận 256 kênh thay vì 512, nhánh P và D khác, thiếu `layer5_d`, không có đầu phụ | code chính thức (m=2, n=3, planes=32, PAPPM, Light_Bag) | 7.625.715 tham số với 19 lớp (bài: 7,6M); 47,2 GMac ở 2048×1024 (bài: 47,6 GFLOPs) | ImageNet / không |
| `edanet_orig` | khối EDA thiếu lớp 1×1 và một cặp tích chập; số kênh 16/64/128 thay vì 15/60/130; độ giãn 14 thay vì 16; đầu ra hai lớp | bài báo và bảng lớp của tác giả (tác giả không công bố code) | 686.698 với 19 lớp (bài: 0,68M); 8,83 GMac ở 512×1024 (bài: 8,97B) | không / không |
| `enet_orig` | decoder bị thay bằng bilinear và hai tích chập 3×3 | code Torch7 của tác giả (e-lab/ENet-training) | 363.141 (bài ENet: 0,37M; bài EDANet ghi 0,36M); 3,93 GMac ở 1024×512 với 20 lớp (bài ESPNetv2 ghi ENet 3,8B) | không / không |
| `espnetv2_orig` | mạng tự chế: 3 tầng, mỗi tầng 1–2 khối EESP, decoder đơn giản | code chính thức, thư mục `segmentation/` | 508.958 với s = 1,25 (xem bên dưới) | không rõ (code có tùy chọn, mặc định không dùng) / không |
| `nanonet_orig` | MobileNetV2 đủ rộng tới 1/32, 4 tầng decoder, 2,70M tham số | code Keras chính thức (NanoNet-A) | **khớp tuyệt đối** Bảng II: 235.425 (A), 132.049 (B), 36.561 (C), tính theo kiểu Keras | ImageNet / không |
| `egeunet_orig` | GHPA viết lại khác hẳn, 159.363 tham số | code chính thức (Apache 2.0) | 53.374 (bài: 0,053M); 0,072 GMac ở 256×256 (bài: 0,072 GFLOPs) | không / không |

Thêm `nanonet_b_orig` và `nanonet_c_orig` chỉ để kiểm tra số tham số. Chỉ cần train `nanonet_orig` (bản A).

**Hệ số s của ESPNetv2:** bài báo không nói dùng s nào cho phân đoạn, code mặc định s = 1. FLOPs bài báo ghi là 2,7B ở 1024×512 và
0,76B ở 384×384. Bộ đếm cho:

| s | GMac ở 1024×512 | GMac ở 384×384 |
|---|---:|---:|
| 1 | 1,69 | 0,48 |
| 1,25 | 2,45 | 0,69 |
| 1,5 | 3,36 | 0,95 |

Bộ đếm bỏ qua BN, PReLU và pooling nên chỉ có thể đếm thấp hơn bài. Vì vậy chỉ s = 1,25 khớp, và đây là một trong các độ rộng
tác giả công bố trọng số ImageNet.

**Nhiều đầu ra khi train.** Khi train, mỗi đầu ra mà mạng gốc dùng để dự đoán mask đều được giám sát bằng `structure_loss` với trọng
số 1, như mọi model khác trong repo. Khi đánh giá, mạng chỉ trả bản đồ cuối.
- `pidnet_s_orig`: đầu P (`seghead_p`) và đầu cuối. Đầu biên `seghead_d` cùng hai loss biên của PIDNet bị bỏ, vì công thức chung không
  có nhãn biên. `seghead_p` chỉ dùng khi train, như trong code gốc. Bộ đo hiệu năng vẫn đếm nó, nên in ra 7,70M thay vì 7,62M; trong
  bài nên ghi số của mạng suy luận là 7,62M.
- `espnetv2_orig`: đầu ra tầng 3 và đầu cuối. Code gốc cũng cộng hai loss với trọng số 1.
- `egeunet_orig`: 5 bản đồ giám sát sâu và đầu cuối. Code gốc dùng trọng số 0,1–0,5 cho 5 bản đồ phụ.

**Đặc điểm của code gốc được giữ nguyên:**
- Trong NanoNet, nhánh tắt 1×1 bị ghi đè nên không nằm trong mạng. Nhờ giữ đúng như vậy mà số tham số khớp tuyệt đối với bài.
- Trong ESPNetv2, 3 lớp PReLU được tạo ra nhưng không dùng (288 tham số).

## 2. Các baseline cũ đã đúng gốc

| Tên | Ghi chú |
|---|---|
| `pranet` | đúng code chính thức, Res2Net-50 pretrain ImageNet. 30,50M chưa tính lớp fc ImageNet không dùng (2,05M) |
| `cmunext` | bản thật sự được dùng nằm trong `cmunext_hat.py`, giống code chính thức 98%, 3,149M (bài: 3,14M) |
| `malunet` | gần đúng: bỏ bias ở tích chập theo chiều sâu, trả logit; 0,177M (bài: 0,175M) |
| `fast_scnn` | tác giả không công bố code; khớp bản viết lại phổ biến (Tramac), 1,135M (bài: 1,11M) |
| `unet` | bản PyTorch phổ biến (milesial) có BN và padding; bài 2015 không có BN và không padding. Nên ghi "U-Net (with BN)" |

## 3. `edanet_eq`

`edanet_eq` nay dựng trên `edanet_orig` (678.580 tham số), cùng khởi tạo nhỏ và hệ số đầu ra ×10 như PolypZero. Kết quả `edanet_eq`
đã train trước đây là của bản cũ, không dùng được nữa. Bản cũ được giữ tên `edanet_eq_v1` chỉ để `select_polypzero.py` chạy lại ra
đúng kết quả chọn model đã có.

## 4. Lệnh train (cùng công thức với các baseline)

```bash
python train.py --model edanet_orig   --seeds 42 --no_periodic
python train.py --model pidnet_s_orig --seeds 42 --no_periodic
python train.py --model enet_orig     --seeds 42 --no_periodic
python train.py --model espnetv2_orig --seeds 42 --no_periodic
python train.py --model nanonet_orig  --seeds 42 --no_periodic
python train.py --model egeunet_orig  --seeds 42 --no_periodic
# đối chứng mới, 3 seed; đặt tên thư mục mới để không lẫn với lần chạy cũ
python train.py --model edanet_eq --seeds 42   --no_periodic --run_name edanet_eq2_seed42
python train.py --model edanet_eq --seeds 3407 --no_periodic --run_name edanet_eq2_seed3407
python train.py --model edanet_eq --seeds 1234 --no_periodic --run_name edanet_eq2_seed1234
```

## 5. Cần ghi rõ trong bài

1. Mọi baseline được train lại bằng cùng một công thức (loss, tăng cường dữ liệu, lịch học), kiến trúc theo code chính thức.
   EDANet được viết theo bài báo vì tác giả không công bố code.
2. PIDNet-S và NanoNet gốc dùng encoder pretrain ImageNet. Ở đây train từ đầu như mọi baseline khác, trừ PraNet.
3. ENet và ESPNetv2 gốc train hai giai đoạn, ở đây train một lần.
4. Các bảng cũ dùng `pidnet_s`, `edanet`, `enet`, `espnetv2`, `nanonet`, `egeunet` là các biến thể, không phải bản gốc. Nếu vẫn giữ trong
   bài thì phải gọi là biến thể.

## 6. Kiểm tra

```bash
python -m unittest tests.test_orig_baselines tests.test_polypzero
```

Các test kiểm tra:
- số tham số so với bài báo, FLOPs của EGE-UNet và EDANet;
- đầu ra và gradient ở ba kích thước train 256, 352 và 448;
- đầu ra lúc đánh giá trùng với đầu ra cuối lúc train;
- không tải trọng số pretrain.

## 7. Hai baseline mới: MK-UNet và TinyU-Net

Cả hai đều viết lại từ code chính thức, giữ nguyên kiến trúc, tên module và cách khởi tạo. Những chỗ thay đổi được ghi trong
docstring của từng file. Cả hai đều không dùng pretrain, giống bản gốc.

| Tên | Bài báo | Code gốc | Kiểm tra với bài báo |
|---|---|---|---|
| `mkunet` | MK-UNet, ICCV 2025 Workshops (CVAMD), arXiv 2509.18493 | SLDGroup/MK-UNet, `mkunet_network.py`, BSD-3 | 315.566 tham số (bài: 0,316M). Các độ rộng khác: T 27.384 (0,027M), S 93.050 (0,093M), M 1.150.166 (1,15M), L 3.758.118 (3,76M). Ở 256×256, thop đếm 0,328 GMac, chỉ đếm tích chập được 0,278; bài ghi 0,314 GFLOPs |
| `tinyunet` | TinyU-Net, MICCAI 2024, LNCS 15009 | ChenJunren-Lab/TinyU-Net, `TinyU-Net.py`, MIT | 481.170 tham số với 2 lớp (bài: 0,48M); 481.105 với 1 lớp. Ở 256×256: 2 × 1,663 GMac (thop) = 3,33 GFLOPs, đúng bằng Bảng 1 |

Đo bằng bộ đo của repo (thop ở 352): `mkunet` 0,32M tham số, 0,62 GMac; `tinyunet` 0,48M tham số, 3,14 GMac.

**Đặc điểm của code gốc được giữ nguyên:**
- MK-UNet tính cả ba đầu phụ `out1`–`out3` nhưng chỉ trả về bản đồ cuối (`return [p4]`). Ba đầu này vẫn được giữ vì chúng nằm trong
  số tham số và FLOPs đã công bố, nhưng không nhận gradient. Mạng chỉ có một đầu ra, cả khi train lẫn khi đánh giá.
- TinyU-Net: nhánh tắt của khối CMRF chỉ bật khi số kênh vào bằng số kênh ra, điều không bao giờ xảy ra trong mạng này. Phóng to
  dùng bicubic. Code gốc mặc định 2 lớp với softmax; ở đây dùng 1 bản đồ logit để train bằng `structure_loss` như mọi model khác.

**Cách train gốc (để ghi vào phụ lục):**

| Mạng | Optimizer, lr | Lịch lr | Epoch | Batch | Ảnh | Loss |
|---|---|---|---|---|---|---|
| MK-UNet, code `train_polyp.py` | AdamW 5e-4, weight decay 1e-4 | cosine xuống 1e-6 | 200 | 8 | 352, {0,75; 1; 1,25}, cắt gradient 0,5 | structure_loss |
| MK-UNet, bài báo | AdamW 1e-4 | không rõ | 200 | 16 | 352 | wBCE + wIoU |
| TinyU-Net, bài báo | Adam 1e-4 | cosine xuống 1e-6 | không rõ | không rõ | 256 | CE + Dice |

Với MK-UNet, lr trong code (5e-4) khác lr ghi trong bài (1e-4); chú thích trong code ghi "0.0005 for CosineAnnealingLR and 0.0001
for no scheduler".

**Lệnh train (cùng công thức baseline):**

```bash
python train.py --model mkunet   --seeds 42 --no_periodic
python train.py --model tinyunet --seeds 42 --no_periodic
```
