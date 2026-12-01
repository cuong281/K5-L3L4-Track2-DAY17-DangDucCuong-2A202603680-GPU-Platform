# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Đặng Đức Cường
- MSSV: 2A202603680
- Lớp: L3A
- Email: cuong28012k4@gmail.com
- Link repo bài nộp: https://github.com/cuong281/K5-L3L4-Track2-DAY17-DangDucCuong-2A202603680-GPU-Platform
- Ngày học Day17 theo lịch lớp: 1/12/2026
- Môi trường S1: Google Colab, Tesla T4 (15 GB, sm_75), driver 580.82.07, PyTorch 2.14.1+cu130, cuDNN 9.28, Python 3.13.16, 2 vCPU
- Laptop S2/S3: Windows, Python 3.11.9, 12 luồng CPU logic
- Nguồn S1: số đo GPU thật trên Colab T4, không dùng fixture.

## 2. Tóm tắt cách làm

Từ profile baseline trên Google Colab Tesla T4 cho thấy CPU là nút thắt chính (`Self CPU` 1.227 s so với `Self CUDA` 0.446 s), bài làm tối ưu S1 lần lượt qua `amp` (ít hiệu quả ở batch 16), tăng `INFER_BATCH` lên 256, chuyển tiền xử lý `uint8` 32×32 sang GPU, loại bỏ `.item()` đồng bộ và tăng `BATCH_SIZE` train lên 64, giúp throughput tăng từ 678 lên 3,500 img/s (train) và từ 1,851 lên 23,662 img/s (inference, agreement 0.998, `T_cold` = 0.20 s). Sang S2, kết quả đo matrix 12 ô và scaling `W1` (`s ≈ 0.167`) xác nhận tác vụ CPU-bound (`W1`) phải dùng `processes` (2.04×, tránh GIL làm `threads` chỉ đạt 1.02×), trong khi tác vụ I/O-bound (`W3`) phù hợp với `async` (4.16×), kết hợp sharding xử lý đủ 6,000/6,000 kiện với độ lệch 1.03×. Khi mô phỏng autoscale trên tải I/O-bound, `policy_queue` (scale theo độ sâu hàng đợi) khắc phục việc `policy_cpu` không scale lần nào do CPU thấp, giảm `p95 wait` từ 190 s xuống 2 s và tổng chi phí từ 40,510.6 xuống 352.6. Kết hợp số đo S1–S2, thiết kế S3 cho hệ thống phân loại kiện hàng LogiX-VN (200 trạm, peak 2,000 req/s, SLO p95 200 ms) bố trí 3 pod ingest (4 process/pod), hàng đợi inference dự phòng 120,000 ảnh cho `T_cold = 60 s`, 1 pod GPU T4 scale qua KEDA theo `queue_depth` và 2 pod result-writer `async`. Hiện cả 5 checkpoint CP1–CP5 đều đã hoàn thành (`python run.py status` đạt 14/14 mục, chưa làm phần bonus YOLOX), nhưng bằng chứng vẫn có giới hạn là lần đo Colab đầu tiên bị mất do reset nên phải đo lại (và `amp` chưa được đo tách riêng tại batch 64), kết quả autoscale S2 dựa trên mô phỏng cục bộ trên laptop, còn S3 mới kiểm tra tĩnh cấu hình và manifest chứ chưa triển khai trên cụm Kubernetes thật.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [results/s1.json](../../results/s1.json) (tag `train-batch64`: X_gpu = 23,662 img/s, T_cold = 0.20 s)
- Môi trường: [results/env.json](../../results/env.json)
- Profile baseline: [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)

| Tag | Raw benchmark | Commit | Train img/s | Infer img/s | Agreement |
|---|---|---|---:|---:|---:|
| baseline | [bench_baseline.json](../../results/s1/bench_baseline.json) | `30d1de6` | 678 | 1851 | 1.000 |
| amp | [bench_amp.json](../../results/s1/bench_amp.json) | `03fed21` | 770 | 1893 | 1.000 |
| infer-batch | [bench_infer-batch.json](../../results/s1/bench_infer-batch.json) | `6a6fdac` | 783 | 2897 | 1.000 |
| gpu-preproc | [bench_gpu-preproc.json](../../results/s1/bench_gpu-preproc.json) | `5953e29` | 957 | 23960 | 0.994 |
| noitem | [bench_noitem.json](../../results/s1/bench_noitem.json) | `89f498a` | 1028 | 24385 | 0.994 |
| train-batch64 (export) | [bench_train-batch64.json](../../results/s1/bench_train-batch64.json) | `b0b1aa0` | 3500 | 23662 | 0.998 |

Thay đổi không giúp ích: `amp`, xem mục tương ứng trong OPTIMISE.md.

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml): commit `6f50866`, trước khi chạy matrix
- Phân tích: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Tổng hợp: [results/s2.json](../../results/s2.json)
- Spawn: `python run.py s2 spawn` chạy sạch sau khi sửa [demo_spawn.py](../../lab/s2/demo_spawn.py) (commit `de6062c`)
- Matrix 12/12: [results/s2/matrix.json](../../results/s2/matrix.json) (commit `de6062c`)
- Scaling W1: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json), Amdahl s ≈ 0.167
- Shard: [results/s2/shard.json](../../results/s2/shard.json): 6000/6000 đúng 1 lần, imbalance 1.03× (commit `fbb5c5c`)
- Hai policy: [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (p95 190 s, cost 40,510.6), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (p95 2 s, cost 352.6)

### S3 — Thiết kế scale

- Ứng dụng: phân loại ảnh kiện LogiX-VN tại 200 trạm (dùng lại ResNet-18 của S1), peak 2,000 req/s, SLO p95 200 ms
- [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (8 câu hỏi tương ứng mục 1–8)
- Manifest: [inference-deployment.yaml](../../submission/s3/manifests/inference-deployment.yaml), [inference-autoscale.yaml](../../submission/s3/manifests/inference-autoscale.yaml), [ingest-deployment.yaml](../../submission/s3/manifests/ingest-deployment.yaml)
- `python run.py s3 check`: 22/22
- Bonus: không làm.

## 4. Quyết định kỹ thuật

Ba quyết định có tác động lớn nhất trong bài làm:

1. **Chuyển resize và normalize sang GPU với đầu vào `uint8` 32×32 (commit `5953e29`, tag `gpu-preproc`):** Profile baseline cho thấy CPU là nút thắt (`Self CPU` 1.227 s > `Self CUDA` 0.446 s; chờ dữ liệu 6.1 ms/step). Khi để Dataset trả về ảnh `uint8` 32×32 và chuyển bước resize 64×64 + normalize sang GPU, dữ liệu truyền CPU→GPU giảm 16× (ít hơn 4× số pixel và 4× byte so với `FP32`), giúp inference throughput tăng vọt từ 2,897 lên 23,960 img/s và p95 giảm từ 12.47 ms xuống 9.34 ms (agreement 0.994). Quyết định này cũng được giữ làm nguyên tắc thiết kế cho tầng ingest ở S3.
2. **Kiểm tra `loss_tail_mean` trước khi tăng `BATCH_SIZE` train lên 64 (commit `b0b1aa0`, tag `train-batch64`):** Để tận dụng GPU mà không làm suy giảm hội tụ khi tăng batch size, tôi kiểm tra `loss_tail_mean` trên batch 32 (1.704) và batch 64 (1.650) trước khi benchmark chính thức, cả hai đều thấp hơn ngưỡng cho phép 2.184 (= 1.15 × baseline 1.899). Lượt đo chính thức đạt 3,500 train img/s (5.16× baseline), 23,662 infer img/s và agreement 0.998.
3. **Scale theo độ sâu hàng đợi (`policy_queue`) thay vì CPU (`policy_cpu`) (commit `fbb5c5c`):** Trong mô phỏng tải I/O-bound ở S2, worker bận chờ I/O nhưng CPU trung bình chỉ ~15% nên `policy_cpu` (ngưỡng 60%) không scale lần nào (`p95 wait = 190 s`, chi phí 40,510.6). `policy_queue` ước lượng tốc độ đến `lam` kèm backlog `obs.waiting`, trừ hao worker đang `starting` và giữ cửa sổ `cold_s` trước khi scale-down, nhờ đó giảm `p95 wait` xuống 2 s, tỷ lệ vi phạm SLO từ 94% xuống 0.6% và chi phí xuống 352.6; cơ chế này được chuyển trực tiếp thành KEDA `ScaledObject` theo `parcel_inference_queue_depth` ở S3 (commit `2e94889`).

**Con số chọn để bảo vệ trong vấn đáp — `X_gpu = 23,662.31 img/s` (làm tròn `23,662 img/s`):**

- **Đo ở đâu và đơn vị:** Đo trực tiếp bằng `run.py s1 bench` trên Google Colab Tesla T4 (`sm_75`), tại cấu hình export `train-batch64` (`INFER_BATCH = 256`, đầu vào `uint8` 32×32, tiền xử lý trên GPU, commit `b0b1aa0`), ghi trong [results/s1.json](../../results/s1.json); đơn vị là ảnh/giây (`img/s`).
- **Thay đổi thế nào khi điều kiện đổi:** Nếu giảm `INFER_BATCH` hoặc đưa tiền xử lý về CPU/PIL (như ở `infer-batch`), `X_gpu` giảm mạnh xuống ~2,897 img/s vì nút thắt CPU hoặc overhead gọi kernel tăng. Trong thiết kế S3, với tải peak 2,000 req/s, 1 GPU T4 (`X·ρ = 23,662 × 0.5 = 11,831 img/s`) chỉ bận ~8.5%; kể cả khi tải thật vọt lên 5,000 req/s thì 1 replica T4 vẫn đủ (~21% công suất). Ngược lại, nếu thay ResNet-18 bằng mô hình nặng hơn nhiều khiến `X_gpu` giảm xuống dưới 4,000 img/s hoặc cửa sổ gom batch 20 ms không gom đủ batch lớn khi lưu lượng thấp, tầng inference sẽ cần tăng số replica GPU.

## 5. Khó khăn và cách xử lý

1. **Ổ C trên laptop bị đầy khi cài PyTorch CUDA:**
   - *Lỗi & dấu hiệu:* Quá trình cài đặt PyTorch bản CUDA trên Windows làm cạn dung lượng trống ổ C nên không thiết lập được môi trường GPU cục bộ.
   - *Cách xử lý:* Tách môi trường — dùng Google Colab Tesla T4 cho toàn bộ phần S1 và giữ laptop Windows (Python 3.11.9, 12 logical CPUs) cho phần CPU của S2 và thiết kế S3.
   - *Kiểm tra lại:* Chạy `python run.py check env` trên Colab xác nhận nhận đủ Tesla T4 (`PyTorch 2.14.1+cu130`, lưu tại [results/env.json](../../results/env.json), commit `759e56d`) và `python run.py check local` đạt yêu cầu trên laptop (commit `c8412ba`).
2. **Colab runtime reset làm mất các lượt đo ban đầu (`baseline`/`amp`) và tải CIFAR chậm:**
   - *Lỗi & dấu hiệu:* Phiên Colab bị reset giữa chừng khiến các file kết quả S1 chưa kịp lưu về máy bị mất, cộng thêm việc tải lại dữ liệu CIFAR chậm khi khởi tạo lại môi trường.
   - *Cách xử lý:* Chạy lại đầy đủ từ `baseline` đến `train-batch64` trên cùng `submission/student.txt` (`2A202603680`), commit từng tag ngay sau khi đo (`30d1de6` → `14d1dba`) và sao lưu đồng bộ về máy cá nhân (qua `git bundle`).
   - *Kiểm tra lại:* Đầy đủ 6 file `bench_*.json`, `profile_baseline_summary.json` và `results/s1.json` khớp commit và qua toàn bộ kiểm tra S1 trong `python run.py grade`.
3. **`demo_spawn.py` tạo pool lặp lại nhiều lần dưới cơ chế `spawn` trên Windows:**
   - *Lỗi & dấu hiệu:* Khi chạy `python run.py s2 spawn`, cơ chế `spawn` khởi tạo tiến trình Python mới và import lại toàn bộ file, khiến đoạn code tạo `ProcessPoolExecutor` chạy lặp lại ở các tiến trình con.
   - *Cách xử lý:* Đưa `mp.set_start_method("spawn", force=True)` và khối `ProcessPoolExecutor(2)` vào trong `if __name__ == "__main__":` ở [demo_spawn.py](../../lab/s2/demo_spawn.py) (commit `de6062c`).
   - *Kiểm tra lại:* Chạy `python run.py s2 spawn` chỉ còn một PID cha tạo pool và trả về đúng danh sách `[0, 1, 4, 9, 16, 25, 36, 49]`.
4. **`run_processes` lỗi vì `lambda` không pickle được và `shard.py` mất/lệch kiện:**
   - *Lỗi & dấu hiệu:* `ProcessPoolExecutor` báo lỗi không pickle được `lambda t: fn(*t)` khi gửi sang worker process; ở `shard.py`, `hash()` mặc định thay đổi theo `PYTHONHASHSEED` của từng process gây mất/trùng kiện, còn key theo depot khiến cụm `HCM` dồn tải lệch về một worker.
   - *Cách xử lý:* Sửa `run_processes` trong [executors.py](../../lab/s2/executors.py) để truyền trực tiếp hàm top-level `fn` cùng `*zip(*tasks)` (commit `de6062c`), và sửa [shard.py](../../lab/s2/shard.py) dùng toàn bộ `parcel_id` làm key kết hợp `hashlib.blake2b` cố định (commit `fbb5c5c`).
   - *Kiểm tra lại:* `python run.py s2 matrix` chạy đủ 12/12 ô và `python run.py s2 shard` đạt 6,000/6,000 kiện đúng 1 lần với imbalance `1.03×`.

## 6. Tự đánh giá

**Đối chiếu CP1–CP5:**

- **CP1 (Môi trường & khai báo):** Hoàn thành — đã tạo `submission/student.txt`, kiểm tra môi trường Colab T4 (`results/env.json`) và laptop (`results/local.json`), chuẩn bị dữ liệu và đổi tên báo cáo.
- **CP2 (S1 — GPU):** Hoàn thành — có profile baseline, 5 tag tối ưu sau baseline (bao gồm phân tích `amp` chưa hiệu quả ở batch 16), export `results/s1.json` từ `train-batch64`, hoàn thiện `STACK.md` và `OPTIMISE.md`.
- **CP3 (S2 — Matrix & Amdahl):** Hoàn thành — commit `predictions.yaml` trước khi đo (`6f50866`), sửa `demo_spawn.py` và `executors.py`, đo đủ 12/12 ô `matrix.json` và `scale_w1_processes.json` (`s ≈ 0.167`).
- **CP4 (S2 — Shard & Autoscale):** Hoàn thành — `shard.py` đạt 6,000/6,000 kiện (imbalance 1.03×), cài `policy_queue` vượt trội `policy_cpu` trên mô phỏng, export `results/s2.json` và phân tích trong `FINDINGS.md`.
- **CP5 (S3 — Thiết kế scale & nộp bài):** Hoàn thành — trả lời đủ 8 câu hỏi trong `DESIGN.md`, hoàn thiện `design.yaml` và 3 manifest đạt `22/22` mục kiểm tra của `python run.py s3 check`, cập nhật báo cáo cá nhân; không làm phần bonus YOLOX.

**Kết quả `python run.py grade` (tự kiểm công khai):**

```text
GPU speed-up targets are provisional: not calibrated for official grading yet.
See RUBRIC.md. This self-check is a practice estimate, not a calibrated GPU score.

Public self-check · scripted points only (estimate)
  ✓  3/3  s1.baseline valid on a GPU
  ✓  6/6  s1.≥3 optimised runs, predictions unchanged
  ✓  8/8  s1.infer speed-up 13.17× (floor 3.0× for Tesla T4)
  ✓  4/4  s1.train speed-up 5.16×, loss not worse
  ✓  2/2  s1.timings internally consistent
  ✓  2/2  s1.results/s1.json exported from a real run
  ✓  3/3  s2.predictions saved before measuring
  ✓  6/6  s2.matrix: 12/12 cells ran
  ✓  3/3  s2.demo_spawn runs under spawn
  ✓  4/4  s2.shard: every parcel exactly once
  ✓  3/3  s2.shard: imbalance 1.03× (≤ 1.25)
  ✓  8/8  s2.queue policy cost vs reference on public seeds (×0.74, ×0.90, ×0.68, ×0.89, ×0.73, ×0.88; ≤ ×1.25 = full)
  ✓  3/3  s2.w1 scaling curve measured (efficiency shape checked by TA)
  ✓ 12/12 s3.consistency checks 22/22

  ████████████████████████████ 67/67 scripted   + 33 judged by TA (RUBRIC.md) + up to 10 bonus
```

Lưu ý: 67/67 trên mới là **điểm script ước tính công khai** (các ngưỡng GPU hiện mang tính tạm thời trước khi hiệu chuẩn chính thức, và lượt chấm thật của `policy_queue` sẽ chạy thêm trên các seed ẩn). **33 điểm còn lại do TA chấm** (10 điểm S1 cho `STACK.md`/`OPTIMISE.md`, 10 điểm S2 cho giải thích dự đoán/Amdahl/so sánh policy trong `FINDINGS.md`, 13 điểm S3 cho chất lượng thiết kế/giả định/đánh đổi/failure mode trong `DESIGN.md` kèm vấn đáp 2 phút) hiện **chưa được chấm**.

### Công cụ AI đã dùng

**Claude (Claude Code, trong VS Code)** đã được dùng cho các việc sau:

- Hướng dẫn từng bước theo CHECKPOINTS, giải thích lỗi và khái niệm (GIL, spawn/pickle, AMP, Amdahl, Little).
- Viết code sửa `lab/s1/pipeline.py` cho từng tag (amp, infer-batch, gpu-preproc, noitem, train-batch64) và ô kiểm tra loss trước khi đổi batch.
- Sửa `lab/s2/demo_spawn.py`, `lab/s2/executors.py` (`run_processes`, `run_async`), `lab/s2/shard.py`; viết `policy_queue` và thử trên 200 seed × 4 mức `T_cold` bằng script tạm.
- Tạo bảng stack trong `STACK.md` từ `env.json`; hỗ trợ soạn khung và chỉnh sửa nội dung cho `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`.
- Tính sizing, viết `design.yaml` (theo ứng dụng, tải và SLO do tôi chọn) và 3 file manifest; khôi phục định dạng Markdown cho `DESIGN.md`.
- Kiểm tra chéo số liệu, lập luận và rà soát báo cáo trước khi nộp.

**Antigravity (Gemini)** đã được dùng cho các việc sau:

- Tổng hợp số liệu và lịch sử commit đã có trong repo để soạn thảo các mục 2, 4, 5, 6 trong báo cáo cá nhân `report/individual/2A202603680_DangDucCuong.md`.
- Chỉnh sửa, bổ sung chi tiết kỹ thuật cho 2 câu trả lời trong `submission/s1/STACK.md`.

**Phần tôi tự làm:** tự chạy toàn bộ quá trình đo và khắc phục sự cố trên Google Colab Tesla T4 và laptop Windows (bao gồm đo lại sau khi Colab reset và đồng bộ kết quả về repo); tự điền và commit 9 dự đoán S2 cùng lý do chọn `n_workers = 4` trước khi chạy matrix (`6f50866`); tự chọn bài toán ứng dụng LogiX-VN (200 trạm, peak 2,000 req/s, SLO p95 200 ms), các giả định tải/độ trễ/chi phí và các tình huống hỏng hóc; tự kiểm chứng toàn bộ bài làm bằng cách đọc hiểu code đã sửa (`pipeline.py`, `demo_spawn.py`, `executors.py`, `shard.py`, `policy.py`), chạy lại các lệnh benchmark và đối chiếu khớp toàn bộ số liệu với `python run.py status`, `python run.py s3 check`, `python run.py grade`.

## 7. Tài liệu tham khảo

- CIFAR-10: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 (qua torchvision).
- PyTorch Automatic Mixed Precision: https://pytorch.org/docs/stable/amp.html
- Python `multiprocessing` (start method spawn, safe importing of main module): https://docs.python.org/3/library/multiprocessing.html
- KEDA ScaledObject: https://keda.sh/docs/latest/reference/scaledobject-spec/
