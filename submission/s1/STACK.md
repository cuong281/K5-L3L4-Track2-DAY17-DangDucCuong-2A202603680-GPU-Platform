
# STACK · Môi trường S1 (Google Colab)

Nguồn: `results/env.json` và `nvidia-smi` trên Colab, ngày 2026-12-01.

## Chuỗi stack, từ phần cứng lên framework

| Tầng | Thành phần | Giá trị | Nguồn |
|---|---|---|---|
| Phần cứng | GPU | Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`, Turing) | env.json `capability` |
| Host | CPU / OS | 2 vCPU, x86_64, Linux 6.6.159+ | env.json `cpu_count`, `os` |
| Kernel driver | NVIDIA driver | 580.82.07, hỗ trợ CUDA tối đa 13.0 | nvidia-smi |
| CUDA runtime | đi kèm wheel torch | 13.0 | `torch.version.cuda` |
| Thư viện | cuDNN | 9.28.0 (92800) | `torch.backends.cudnn.version()` |
| Framework | PyTorch | 2.14.1+cu130, Python 3.13.16 | env.json `torch`, `python` |
| Ứng dụng | lab/s1/pipeline.py | ResNet-18, 64×64 | repo |

GPU T4 (sm_75) → driver 580.82.07 (CUDA ≤ 13.0) → CUDA runtime 13.0 (trong wheel) → cuDNN 9.28 → PyTorch 2.14.1 → pipeline.py

## Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Nếu wheel PyTorch đi kèm CUDA runtime mới hơn phiên bản CUDA tối đa mà NVIDIA driver trên host hỗ trợ, khi kiểm tra hoặc khởi tạo CUDA chương trình sẽ báo lỗi tương thích: `torch.cuda.is_available()` trả về `False` kèm cảnh báo driver quá cũ (ví dụ `The NVIDIA driver on your system is too old`), hoặc khi gọi khởi tạo CUDA sẽ văng lỗi `RuntimeError: CUDA error: CUDA driver version is insufficient for CUDA runtime version`.

Lỗi này nằm trực tiếp ở **ranh giới giữa kernel driver và CUDA runtime (`driver ↔ CUDA runtime`)**, **không phải ở phần cứng GPU hay ở tầng PyTorch**. Vì PyTorch wheel đóng gói sẵn CUDA runtime nhưng mọi lệnh gọi thiết bị vẫn phải đi qua NVIDIA kernel driver, nên driver luôn phải mới hơn hoặc bằng phiên bản CUDA runtime mà wheel yêu cầu. Trong môi trường Colab này, driver `580.82.07` hỗ trợ CUDA tối đa `13.0` khớp với CUDA runtime `13.0` của wheel nên chạy bình thường; nếu dùng wheel mới hơn `13.0`, cần nâng cấp NVIDIA driver hoặc chọn wheel build cho CUDA `≤ 13.0`.

## Câu 2: Image chỉ build cho sm_90 chạy trên T4

Không thể chạy CUDA kernel chỉ biên dịch cho `sm_90` (kiến trúc Hopper) trên GPU Tesla T4 có compute capability `sm_75` (kiến trúc Turing). Lỗi `CUDA error: no kernel image is available for execution on the device` sẽ xuất hiện **khi chạy CUDA kernel đầu tiên** trên GPU (ví dụ lúc gọi `.to("cuda")` hoặc chạy phép tính tensor đầu tiên), **không phải lúc `import torch`**.

Ngoài ra, mã trung gian PTX chỉ có thể được driver biên dịch JIT lên GPU có kiến trúc **bằng hoặc mới hơn** kiến trúc đích (forward-compatible), nên ngay cả PTX biên dịch cho `compute_90` cũng **không thể chạy ngược** trên Tesla T4 (`sm_75`). Cách khắc phục là build lại image/CUDA extension có kèm `sm_75` hoặc nhúng PTX ở mức `≤ compute_75` để driver biên dịch JIT sang mã máy cho T4.
