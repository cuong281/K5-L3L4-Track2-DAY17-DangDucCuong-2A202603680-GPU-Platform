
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

Nếu PyTorch wheel sử dụng CUDA runtime mới hơn phiên bản CUDA tối đa mà NVIDIA driver hỗ trợ, có thể xảy ra lỗi tương thích khi khởi tạo CUDA hoặc thực thi các phép tính trên GPU. Vì PyTorch wheel sử dụng CUDA runtime riêng nhưng vẫn cần NVIDIA driver để giao tiếp với GPU, nên driver phải hỗ trợ phiên bản runtime tương ứng. Trong môi trường Colab này, driver 580.82.07 hỗ trợ CUDA tối đa 13.0 và PyTorch sử dụng CUDA 13.0 nên tương thích. Nếu wheel yêu cầu phiên bản mới hơn 13.0 thì cần cập nhật driver hoặc sử dụng wheel CUDA phù hợp.

## Câu 2: Image chỉ build cho sm_90 chạy trên T4

Không thể chạy trực tiếp CUDA kernel chỉ được build cho `sm_90` trên GPU Tesla T4 có compute capability `sm_75`, vì hai GPU sử dụng kiến trúc khác nhau. `sm_90` thuộc kiến trúc Hopper, còn `sm_75` thuộc kiến trúc Turing. Khi chạy, chương trình có thể báo lỗi `no kernel image is available for execution on the device`. Cách khắc phục là build lại CUDA extension/image có hỗ trợ `sm_75` hoặc sử dụng PTX tương thích với T4 nếu có và được driver hỗ trợ.
