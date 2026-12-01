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

(tự viết)

## Câu 2: Image chỉ build cho sm_90 chạy trên T4

(tự viết)
