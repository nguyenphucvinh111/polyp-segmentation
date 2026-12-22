# Ablation của PolypZero (`polypzero_c8_in`)

**Trạng thái: chưa có kết quả ablation.** Tài liệu này cố định trước các biến thể, seed, thước đo và cách kiểm định, khi chưa có
kết quả nào. Code: `models/polypzero_ablation.py` (các biến thể), `experiments/polypzero_ablation.py` (đưa run vào, chấm từng ảnh,
báo cáo, đo cơ chế), `tests/test_polypzero_ablation.py`. Cách train ở mục 4.

Không dùng pretrain ở bất kỳ biến thể nào. Mọi biến thể train bằng đúng lệnh của các baseline, chỉ đổi tên model:

```bash
python train.py --model polypzero_abl_<biến thể> --seeds S --no_periodic
```

Thêm `--run_name` và `--output_root` thì chỉ đổi nơi lưu file, không đổi cách train.

## 1. Ba module đề xuất

Khung chung không phải đóng góp: stem, kim tự tháp 1/4 đến 1/32 với khối residual, decoder cộng, bốn đầu ra được giám sát như PraNet.
Bài báo đề xuất ba module, mỗi module có một phát biểu kiểm chứng được.

### M1. RR-Conv: tích chập xoay theo vành (ring-rotated convolution)

- **Cách làm.** Mỗi bộ lọc 3×3 học được dùng ở 8 hướng. Hướng g lấy bằng cách dịch vành 8 điểm ảnh quanh tâm đi g vị trí: chỉ hoán vị
  chỉ số, không nội suy. Mỗi đặc trưng có 8 kênh, một kênh cho mỗi hướng. Lớp giữa mạng nối hướng h của đầu vào với hướng g của đầu ra
  bằng bộ lọc riêng cho hiệu (h − g) mod 8. 8 kênh của một đặc trưng dùng chung một BatchNorm. Mỗi đầu ra cộng 8 hướng lại.
- **Tính chất.** Dịch 2 vị trí đúng bằng xoay 90°. Max-pool 2×2, nội suy bilinear và padding 0 đều giao hoán với xoay 90° khi cạnh ảnh
  chia hết cho 32, nên mặt nạ dự đoán xoay theo ảnh **chính xác** ở 90°, 180°, 270° (`test_rotation_invariance_comes_from_ring_rotation`).
  Ở 45° chỉ gần đúng, vì bộ lọc 3×3 được xoay theo vành điểm ảnh.
- **Chi phí.** Cùng số kênh thì ít hơn 8 lần tham số nhưng cùng FLOPs. Cùng số tham số thì mỗi lớp rộng hơn √8 lần.
- **Phát biểu cần kiểm.** (a) Hơn bộ lọc độc lập có cùng ngân sách tham số (`no_rr`). (b) 8 hướng hơn 4 hướng có cùng tham số (`c4`).
  (c) Bộ lọc độc lập có cùng FLOPs (`no_rr_wide`) cần tới 8 lần tham số. Đây là mốc tham chiếu nằm ngoài ngân sách 1 triệu: nếu nó hơn
  PolypZero thì phải viết đúng như vậy. (d) Cơ chế: khớp tuyệt đối khi xoay 90°, và ổn định hơn ở 15°, 30°, 45° (lệnh `views`).

### M2. ACI: khởi tạo theo Adam (Adam-calibrated initialisation)

- **Cách làm.** Mọi bộ lọc khởi tạo N(0; 0,003²); lớp nào cũng có BatchNorm ngay sau. Đầu ra (không có BatchNorm) khởi tạo cùng σ,
  bias 0, logit nhân 10.
- **Lý do.** Đã nêu ở mục 1 của `POLYPZERO.md`. Adam dịch mỗi trọng số một đoạn gần bằng lr ở mỗi bước. Lớp đứng trước BatchNorm chỉ
  phụ thuộc vào hướng của trọng số. Vì vậy cos(trọng số sau train, lúc khởi tạo) ≈ 1/√(1 + Σlr²/σ²). Với công thức train chung
  (lr 1e-4, giảm 10 lần ở epoch 50, 163 bước mỗi epoch), Σlr² sau 100 epoch là 8,07·10⁻⁵. Thay số vào công thức (**chưa đo**):
  với σ = 0,003, cos ≈ 0,32; với khởi tạo mặc định của PyTorch cho lớp 128 kênh vào (σ ≈ 0,017), cos ≈ 0,88, tức bộ lọc vẫn gần như
  ngẫu nhiên.
- **Phải nói thẳng trong bài.** Với trọng số đứng trước BatchNorm, chia σ cho c tương đương nhân lr của riêng các trọng số đó với c
  (bỏ qua eps và clip). Vậy ACI là tăng bước học hiệu dụng của các bộ lọc mà vẫn giữ nguyên optimizer, lr và lịch lr của baseline.
  Đối chứng `edanet_eq` (EDANet gốc + ACI) cho thấy ACI đứng riêng không làm baseline tốt lên: Dice val 0,8912 so với 0,9024, mới
  1 seed. Kết luận cuối phải chờ 3 seed.
- **Phát biểu cần kiểm.** (a) Bỏ ACI làm kết quả giảm (`no_aci`). (b) Cơ chế: cos đo được của `full` thấp hơn nhiều so với `no_aci`, và
  khớp công thức (lệnh `motion`). (c) Độ nhạy theo hằng số: σ = 0,001 và 0,01 (`sigma_1e-3`, `sigma_1e-2`), hệ số đầu ra 1 (`gain_1`).

### M3. FoV-Std: chuẩn hóa trong vùng nhìn (field-of-view standardisation)

- **Cách làm.** Mặt nạ vùng nhìn gồm mọi điểm ảnh có ít nhất một kênh sáng hơn ngưỡng −1,6 (đã chuẩn hóa ImageNet; điểm đen thật nằm
  dưới −1,8). Mỗi kênh được chuẩn hóa bằng trung bình và độ lệch chuẩn của chính ảnh đó trong mặt nạ (eps 0,01).
- **Lý do.** Ảnh nội soi có viền đen, rộng hẹp khác nhau theo máy và bộ dữ liệu. Độ sáng và tương phản thay đổi theo từng ca. Nếu mặt
  nạ giữ nguyên, phép biến đổi a·x + b (a > 0) trên từng kênh không làm đổi đầu vào của mạng.
- **Phát biểu cần kiểm.** (a) Bỏ FoV-Std làm kết quả giảm (`no_fov`). Giả thuyết đặt trước: mức giảm trên các tập chưa thấy (CVC-300,
  ColonDB, ETIS; cột Unseen) lớn hơn trên Kvasir và ClinicDB (cột Seen). (b) Mặt nạ có tác dụng: chuẩn hóa trên cả ảnh (`global_std`)
  kém hơn. (c) Cơ chế: khớp khi đổi màu, và khi thêm viền đen 24 hoặc 48 px (lệnh `views`).

Giám sát sâu không phải đóng góp, nhưng vẫn đo phần đóng góp của nó (`no_ds`).

## 2. Các biến thể

Số tham số và GMAC đếm bằng code (thop ở 352×352, như bảng baseline). Thời gian train mới chỉ đo cho `full`: khoảng 1,5 giờ/run trên
T4, tính cả test. Các biến thể còn lại chưa đo.

| Pha | Tên `polypzero_abl_…` | Thay đổi so với full | Tham số | GMAC |
|---|---|---|---:|---:|
| – | (`polypzero_c8_in`) | full, không train lại | 873.844 | 4,85 |
| A | `no_rr` | bộ lọc độc lập; độ rộng chia √8: (24, 44, 68, 92), stem (12, 16) | 886.884 | 0,65 |
| A | `no_aci` | khởi tạo mặc định của PyTorch, hệ số đầu ra 1 | 873.844 | 4,85 |
| A | `no_fov` | bỏ chuẩn hóa ảnh (chính là `polypzero_c8`) | 873.844 | 4,85 |
| B | `c4` | 4 hướng (bước 90°, chính xác); độ rộng chia √2: (44, 92, 136, 180), stem (24, 32) | 873.487 | 2,44 |
| B | `global_std` | chuẩn hóa trên mọi điểm ảnh, tính cả viền đen | 873.844 | 4,85 |
| B | `no_rr_wide` | bộ lọc độc lập, giữ độ rộng của full (cùng FLOPs) | 6.990.724 | 4,89 |
| C | `sigma_1e-3`, `sigma_1e-2` | σ của ACI 0,003 → 0,001 / 0,01 | 873.844 | 4,85 |
| C | `gain_1` | hệ số đầu ra 10 → 1 | 873.844 | 4,85 |
| C | `no_ds` | chỉ giám sát đầu ra cuối | 873.769 | 4,85 |
| D | `plain`, `rr_only`, `aci_only`, `fov_only` | phần còn lại của thiết kế 2×2×2 trên M1, M2, M3 | 886.884 hoặc 873.844 | 0,65 hoặc 4,85 |

- "Khởi tạo mặc định" là U(±1/√fan_in) của `nn.Conv2d`, tính với fan_in của phép tích chập thường tương đương. Với RR-Conv đó là bộ lọc đã
  trải ra; với đầu ra, đó là 1×1 trên mọi kênh hướng.
- Bỏ một thành phần thì nó bị bỏ theo cùng một cách ở mọi ô của thiết kế 2×2×2 (có test kiểm tra).
- `full` và `no_fov` cho ra đúng từng trọng số và từng đầu ra của `polypzero_c8_in` và `polypzero_c8` (có test).

## 3. Quy tắc đặt trước

1. **Seed:** 42, 3407, 1234 cho mọi biến thể. Báo cáo mean ± std (độ lệch chuẩn mẫu, ddof 1).
2. **Checkpoint:** epoch có Dice val cao nhất trên 145 ảnh validation tách từ tập train (`best.pth`), giống mọi baseline.
3. **Thước đo chính:** trung bình mDice trên 5 tập test (cột Mean). Phụ: mDice từng tập, Seen (ClinicDB, Kvasir), Unseen (CVC-300,
   ColonDB, ETIS), mIoU.
4. **Kiểm định so với full:**
   - Lấy Dice từng ảnh test, trung bình qua các seed có ở cả hai bên.
   - Hiệu được tính như cột Mean: trung bình trong từng tập, rồi trung bình 5 tập.
   - Khoảng tin cậy 95% bằng bootstrap: lấy mẫu lại ảnh trong từng tập, 10.000 lần.
   - p-value bằng phép đảo dấu ngẫu nhiên (sign-flip) trong từng tập, 10.000 lần, hai phía.
   - Hiệu chỉnh Holm trên mọi biến thể có trong báo cáo.
   - Kèm số seed mà biến thể kém hơn full ("worse", ví dụ 3/3).
5. **Cách viết kết luận:** chỉ viết "module X có ích" khi biến thể bỏ X kém hơn ở cả 3 seed, khoảng tin cậy không chứa 0 và p Holm < 0,05.
   Thiếu một trong ba điều kiện thì viết "không thấy khác biệt có ý nghĩa".
6. **Tập test chỉ để báo cáo.** Không đổi model chính, epoch, ngưỡng hay siêu tham số theo kết quả ablation. Nếu một biến thể hơn full
   trên test, ghi đúng như vậy. Muốn dùng biến thể đó thì phải có một vòng chọn mới, đặt trước và chỉ dựa trên val.
7. **Cùng luồng dữ liệu.** Mọi biến thể để bộ sinh số ngẫu nhiên của torch đúng ở trạng thái mà `polypzero_c8_in` để lại. Vì vậy với
   cùng seed, mọi biến thể thấy cùng thứ tự batch, cùng tỉ lệ ảnh và cùng tăng cường dữ liệu như full. Biến thể giữ nguyên hình dạng
   tham số thì cũng bắt đầu từ đúng trọng số của full, trừ phần bị đổi (có test). GPU không tất định nên các run không trùng từng bit.
8. **Cùng code train với full.** Từ commit đầu tiên có `polypzero_c8_in` (adef029) đến `main`, `train.py`, `utils/` và `loss/`
   không đổi. Trong `models/polypzero.py` chỉ phần đối chứng `edanet_eq` thay đổi. Vì vậy run full nào train từ commit adef029 trở về
   sau cũng dùng cùng code train với các biến thể. Từ commit đưa ablation lên `main`, các file `train.py`, `utils/`, `loss/`,
   `models/polypzero.py` và `models/polypzero_ablation.py` được giữ nguyên cho đến khi xong ablation. Nếu buộc phải sửa, chỗ sửa sẽ
   được ghi ở đây. Lệnh `report` kiểm tra lại model, seed, công thức train, 100 epoch và split của từng run. Run train bằng
   `train.py --output_root` lấy các thông tin này từ `logs/<run>_config.json`; run đưa vào bằng `adopt` lấy từ output của notebook.
9. **Mô hình chính đã chọn trước.** `polypzero_c8_in` được chọn trước khi bài thử `cross` có kết quả. Nếu quy tắc ở mục 4 của
   `POLYPZERO.md` chọn ra model khác, phải nói rõ điều đó trong bài.

## 4. Cách train

Dùng notebook Colab cũ. Mỗi phiên train một model với một seed, và chỉ đổi tên model và seed trong lệnh train:

```bash
!python train.py --model polypzero_abl_no_rr --seeds 42 --no_periodic
```

- Không thêm cờ nào khác.
- Sau mỗi run, giữ **cả hai file**: `best.pth` và notebook `.ipynb` còn nguyên phần output. Phần output là bằng chứng về model,
  seed, công thức train, 100 epoch và bảng test.
- Đặt tên hai file giống nhau, ví dụ `polypzero_abl_no_rr_seed42.pth` và `polypzero_abl_no_rr_seed42.ipynb`.
- Ô tạo file zip ghi một tên cố định (`malunet_seed42.zip`). Hãy đổi tên đó cho từng run, nếu không run sau sẽ ghi đè run trước.
- Nên thêm `!git log -1 --format='commit %H'` ngay sau khi clone, để notebook ghi lại commit code đã dùng.

Thứ tự đề xuất là từng pha một, mỗi model 3 seed (42, 3407, 1234). Ước tính lấy 1,5 giờ/run, tức thời gian đo được của full. Các
biến thể có bộ lọc độc lập (`no_rr`, `plain`, `aci_only`, `fov_only`) ít phép tính hơn 7 lần, nhưng chưa đo thời gian.

| Pha | `--model` | Số run | Ước tính trên T4 |
|---|---|---:|---|
| A | `polypzero_abl_no_rr`, `polypzero_abl_no_aci`, `polypzero_abl_no_fov` | 9 | ≤ 13,5 giờ |
| B | `polypzero_abl_c4`, `polypzero_abl_global_std`, `polypzero_abl_no_rr_wide` | 9 | ≤ 13,5 giờ |
| C | `polypzero_abl_sigma_1e-3`, `polypzero_abl_sigma_1e-2`, `polypzero_abl_gain_1`, `polypzero_abl_no_ds` | 12 | ≤ 18 giờ |
| D | `polypzero_abl_plain`, `polypzero_abl_rr_only`, `polypzero_abl_aci_only`, `polypzero_abl_fov_only` | 12 | ≤ 18 giờ |

Tối thiểu cho bài báo là A + B (18 run). C và D làm khi còn thời gian GPU. Model đầy đủ là `polypzero_c8_in`. Seed 42 đã có nên
không train lại; seed 3407 và 1234 train như cũ.

**Phân tích, sau khi có file.** Phải chạy trên Colab có GPU, vì cần dữ liệu test. Đưa mọi cặp `.pth` + `.ipynb` vào một thư mục trên
Drive, rồi chạy các lệnh sau (OUT là thư mục kết quả trên Drive, ví dụ `/content/drive/MyDrive/polyp_runs`):

```bash
python experiments/polypzero_ablation.py adopt  --output_root OUT --folder THU_MUC_CHUA_FILE
python experiments/polypzero_ablation.py status --output_root OUT      # run nào đã có
python experiments/polypzero_ablation.py score  --output_root OUT      # Dice/IoU từng ảnh từ best.pth
python experiments/polypzero_ablation.py report --output_root OUT      # bảng, kiểm định, LaTeX
python experiments/polypzero_ablation.py motion --output_root OUT      # cơ chế của ACI
python experiments/polypzero_ablation.py views  --output_root OUT      # cơ chế của RR-Conv và FoV-Std, chỉ ảnh val
```

- `adopt` không train lại.
  - Nó đọc model và seed từ output của notebook, rồi đặt tên run như `train` sẽ đặt (ví dụ `pzabl_no_rr_seed42`).
  - Nó kiểm tra công thức train, split 1305/145 và 100 epoch.
  - Nó đối chiếu checkpoint với epoch tốt nhất mà notebook in ra.
  - Bảng test in trong notebook trở thành `metrics.csv`.
  - Đã thử với file `polypzero_c8_in.pth` + `.ipynb` seed 42 của bạn: nhận đúng epoch 72, Dice val 0,9297, Mean test 0,8368.
- `score` chạy ảnh test qua đúng code `Evaluator` đã tạo bảng test. Nó không ghi file nào nếu trung bình từng ảnh lệch quá 0,001
  so với `metrics.csv`. Nhờ vậy cũng kiểm tra được rằng `.pth` khớp với notebook.

Cách khác: `python experiments/polypzero_ablation.py train --output_root OUT --phases A` tự train lần lượt mọi run của pha A. Kết
quả lưu lên Drive sau mỗi epoch, và chạy lại lệnh thì run dở được train tiếp. Không chạy cùng một pha ở hai phiên Colab cùng lúc.

## 5. Đầu ra (trong `OUT/polypzero_ablation/`)

| File | Nội dung |
|---|---|
| `summary.md`, `summary.csv` | mỗi biến thể một dòng: n seed, tham số, GMAC, mDice từng tập, Mean, Seen, Unseen, mIoU, val, Δ, khoảng tin cậy, p Holm, kết quả kiểm tra |
| `table.tex` | bảng cho bài (cần `booktabs` và `graphicx`); † là p Holm < 0,05 |
| `runs.csv` | mỗi run một dòng |
| `factorial.csv` | hiệu ứng chính và tương tác của M1, M2, M3 (chỉ có khi đủ 8 ô) |
| `motion.csv` | cos(trọng số sau train, lúc khởi tạo) đo được và theo công thức |
| `views.csv` | độ khớp khi xoay 90°, lật, xoay 15/30/45°, đổi màu, viền đen |

p-value không nhỏ hơn được 1/10.001, nhân với số biến thể khi hiệu chỉnh Holm. Khi đạt mức đó, ghi "p < 0,001" (hoặc mức tương ứng).

## 6. Gợi ý cách viết

- **Phương pháp:** mỗi module một mục con, theo thứ tự cách làm, lý do, chi phí. Kèm hình 8 hướng của một bộ lọc 3×3 và đường đi của
  hướng qua mạng.
- **Ablation:** bảng chính lấy pha A và B, bảng phụ lấy D. Hình cơ chế: cos đo được so với công thức (`motion`); độ khớp theo góc xoay
  (`views`). Pha C để ở phụ lục nếu chỉ dùng để chứng minh không nhạy với hằng số.
- **Câu hỏi reviewer dễ hỏi, và chỗ trả lời:**
  1. "RR-Conv tốn FLOPs hơn 7 lần so với `no_rr`." Đưa cả `no_rr` (cùng tham số) và `no_rr_wide` (cùng FLOPs) vào bảng.
  2. "ACI chỉ là tăng lr." Đúng với các bộ lọc, và mục M2 nói thẳng điều đó. Điểm khác là optimizer và lịch lr vẫn là của baseline.
     Báo cáo `edanet_eq` 3 seed.
  3. "FoV-Std chỉ là instance norm trên ảnh." Trả lời bằng `global_std`.
  4. "Xoay 45° theo vành không phải phép xoay thật." Trả lời bằng `c4` và độ khớp ở 15°, 30°, 45°.
  5. "3 seed là ít." Báo cáo từng seed, kiểm định trên từng ảnh test, và nêu rằng mọi biến thể dùng chung luồng dữ liệu.
  6. "Có chọn trên test không?" Không: quy tắc ở mục 3 được đặt trước, và val tách từ tập train.
- **Nguồn liên quan:** mục 7 của `POLYPZERO.md` (bước học hiệu dụng khi có BatchNorm; tích chập đối xứng xoay trong ảnh y khoa; benchmark
  C8/D4 trên Kvasir-SEG). Trước khi viết "lần đầu", cần tra kỹ các công trình về tích chập nhóm và xoay bộ lọc theo vành.
