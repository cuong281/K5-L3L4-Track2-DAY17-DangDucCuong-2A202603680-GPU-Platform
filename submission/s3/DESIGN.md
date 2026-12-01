# LogiX-VN: phân loại ảnh kiện hàng tại 200 trạm phân loại

## 1. Ứng dụng và tải

**Bài toán.** Mỗi trạm phân loại có camera đặt phía trên băng chuyền. Với mỗi kiện, camera gửi một ảnh crop 32×32, dịch vụ trả về nhãn lớp (ResNet-18 từ Section 1), và nhãn đó điều khiển cửa gạt đẩy kiện vào đúng làn.

**Đường đi của một request:**

1. Camera chụp khi kiện đi qua cảm biến.
2. Crop vùng kiện hàng thành ảnh uint8 32×32 ngay tại trạm (khoảng 3 KB/ảnh RGB).
3. Ingest (CPU, Python, nhiều process) nhận ảnh, decode, kiểm tra, rồi đẩy vào hàng đợi inference.
4. Inference (GPU T4) gom batch động (tối đa 256 ảnh hoặc cửa sổ 20 ms), resize trên GPU, chạy model.
5. Result-writer (IO, async) gửi lệnh tới PLC cửa gạt trước, sau đó mới ghi nhãn vào DB kiện hàng (ghi DB là bất đồng bộ, best-effort).
6. Cửa gạt đẩy kiện vào làn tương ứng. Nếu đến hạn mà chưa có nhãn, kiện đi làn thủ công.

**Tải:**

| Đại lượng | Giá trị |
|---|---|
| Số trạm | 200 |
| Tốc độ mỗi băng chuyền lúc peak | 10 kiện/s |
| λ peak | 200 × 10 = 2,000 req/s |
| peak / avg | 3 (peak khi xe tải về lúc đổi ca) |
| λ trung bình | 2000 / 3 ≈ 667 req/s (≈ 57.6 triệu request/ngày) |
| SLO | p95 ≤ 200 ms |

**Vì sao SLO là 200 ms.** Đây là thời gian kiện chạy trên băng chuyền từ camera tới cửa gạt. Nhãn phải tới trước khi kiện tới cửa gạt. Về muộn hơn thì kiện đã đi qua và nhãn không còn tác dụng.

**Vì sao 100× người dùng tương ứng với 200 trạm.** Hiện có 1 trạm. Tăng 100× thành 100 trạm, mỗi trạm có 2 băng chuyền, tương đương 200 trạm (200 điểm chụp). Mỗi băng chuyền 10 kiện/s lúc peak, nên tổng là 2,000 req/s.

**Nếu giả định sai: tải thật là 5,000 req/s.**

| Tầng | Công thức | Replica |
|---|---|---|
| GPU inference | ⌈5000 / 11,831⌉ | 1 (vẫn đủ, GPU bận ≈ 21%) |
| Ingest (CPU) | ⌈5000 / 849⌉ | 6 (gấp đôi so với 3) |
| Result-writer | ⌈5000 / 1,920⌉ | 3 |
| Headroom hàng đợi khi cold start | 5000 × 60 | 300,000 ảnh |

Kết luận: nếu ước lượng tải sai, tầng CPU vỡ trước, không phải GPU.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

**GPU không phải nút thắt (S1).** X_gpu = 23,662 img/s (T4, batch 256). Ở peak, GPU chỉ bận:

```
2000 / 23,662 ≈ 8.5%
```

**Tầng ingest (Python) phải scale bằng process (S2).**

| Cách song song | Speedup | Ghi chú |
|---|---|---|
| W1, threads | 1.02× | Bị GIL chặn |
| W1, processes, n = 4 | 2.83× | Phần nối tiếp s ≈ 0.167 |
| W3 (result-writer), async | 4.16× | Tải IO-bound |

Vì vậy:

- **Ingest:** 4 process mỗi pod, scale ngang thêm pod. Không dùng threads.
- **Result-writer:** async IO với giới hạn concurrency (`asyncio.Semaphore`, 64 request đang xử lý mỗi pod).

**Bài học từ S1 và thiết kế áp dụng nó.** Trong S1, tiền xử lý bằng PIL trên CPU từng là nút thắt, và chỉ được gỡ khi chuyển sang GPU. Thiết kế này làm theo đúng bài học đó: trạm gửi uint8 32×32, còn resize, chuẩn hoá và ép kiểu đều làm trên GPU ngay trong batch. Tầng ingest chỉ còn decode, validate và enqueue.

## 3. Sizing

Công thức: `replicas = ⌈λ / (X · ρ)⌉`; số request đang xử lý `L = λ · W` (định luật Little).

| Tầng | X / replica | ρ | X·ρ | λ peak | Replica | W | L = λW |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ingest (CPU, 4 process) | 1,414.8 req/s | 0.6 | 849 | 2,000 | 3 | 5 ms | 10 |
| Inference (GPU T4) | 23,662 img/s | 0.5 | 11,831 | 2,000 | 1 | 30 ms | 60 |
| Result-writer (async) | 3,200 req/s | 0.6 | 1,920 | 2,000 | 2 | 20 ms | 40 |

**Nguồn của X:**

- **Ingest:** giả định 500 img/s mỗi process × S(4) = 2.83 (đo cho W1 processes ở S2) = 1,414.8.
- **Inference:** đo ở S1.
- **Result-writer:** giả định 20 ms mỗi lần ghi, 64 request đang xử lý mỗi pod, nên 64 / 0.02 = 3,200.

Tổng vCPU: ingest 3 × 4 + writer 2 × 1 = 14 vCPU.

**Vì sao ρ = 0.5 cho GPU nhưng 0.6 cho CPU.**

- GPU chỉ có 1 replica và cold start 60 s. Khi tải vượt thì không thêm pod kịp, nên cần chừa dư cho burst và cho λ·T_cold trong lúc pod thay thế khởi động.
- Gần bão hoà, batch phải chờ nhau và p95 tăng rất nhanh.
- Pod CPU cold start chỉ 5–10 s, rẻ và scale ngang mịn, nên chạy "nóng" hơn (0.6) vẫn an toàn.

**Headroom khi cold start.**

```
λ · T_cold = 2000 × 60 = 120,000 ảnh ≈ 120,000 × 3 KB ≈ 370 MB
```

**Vì sao T_cold đo được 0.2 s mà vẫn giả định 60 s.** 0.2 s chỉ là phần nạp model đo trong S1. Một pod GPU mới còn phải được lên lịch lên node, lấy image (dù đã cache trên node pool), khởi tạo CUDA, tải weights, chạy batch warm-up và qua readinessProbe. Thiết kế phải chịu được toàn bộ khoảng thời gian đó, nên dùng 60 s.

**Ngân sách độ trễ:**

| Thành phần | ms |
|---|---:|
| Ingest | 5 |
| Inference (cửa sổ batch ≤ 20 ms + ~9.5 ms p95 mỗi batch 256) | 30 |
| Result-writer | 20 |
| Mạng (khoảng 4 chặng × 5 ms) | ~20 |
| **Tổng** | **~75** |
| Còn dư so với SLO 200 ms | ~125 ms |

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph EDGE["200 trạm"]
    CAM[Camera] --> CROP[Crop uint8 32×32]
  end
  subgraph K8S["Kubernetes cluster"]
    ING["Ingest<br/>CPU, 4 process/pod<br/>3 replicas"]
    Q["Hàng đợi inference<br/>Kafka / Redis<br/>giữ ≥ 120k ảnh"]
    INF["Inference<br/>T4, batch ≤ 256 / 20 ms<br/>1 replica"]
    RW["Result-writer<br/>async, 2 replicas"]
    KEDA[KEDA]
    ING --> Q --> INF --> RW
    Q -. queue_depth .-> KEDA
    KEDA -.-> INF
  end
  CROP --> ING
  RW -- "1. lệnh phân loại" --> PLC[PLC cửa gạt]
  RW -- "2. ghi async" --> DB[(DB kiện hàng)]
  PLC -- "quá hạn 200 ms" --> MAN[Làn thủ công]
```

**Vì sao cần hàng đợi đặt trước GPU.**

- **Hấp thụ cold start:** khi pod GPU khởi động lại, 120,000 ảnh nằm trong hàng đợi thay vì bị từ chối. Trong lúc đó kiện vẫn chạy và đi làn thủ công.
- **Gom batch:** X_gpu = 23,662 img/s đo ở batch 256. Hàng đợi cho phép GPU kéo một lô tối đa 256 ảnh hoặc chờ tối đa 20 ms. Khi có burst, batch lớn dần về 256 nên thông lượng tăng mà không cần thêm pod.
- **Tách nhịp:** tầng ingest và GPU không phải chạy cùng nhịp.

**Mỗi tầng scale theo tín hiệu gì.**

| Tầng | Tín hiệu | Lý do |
|---|---|---|
| Ingest | queue_depth | Đo trực tiếp việc còn tồn, phản ứng trước khi CPU kịp tăng |
| Inference | queue_depth (`parcel_inference_queue_depth`) | Số ảnh chưa xử lý trước GPU |
| Result-writer | concurrency | Tải IO async: số request đang xử lý so với giới hạn 64/pod |

**Vì sao không scale theo CPU.** CPU là tín hiệu trễ và gián tiếp: hàng đợi đã dồn mà CPU có thể vẫn trông bình thường. Kết quả S2:

> policy theo CPU: p95 = 190 s · policy theo hàng đợi: p95 = 2 s

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

**Loại: NVIDIA T4 (`nvidia-tesla-t4`).**

- Có tensor core fp16.
- Rẻ (khoảng $0.35/giờ).
- Ở peak chỉ dùng 8.5% công suất, nên GPU mạnh hơn là lãng phí.

**Số lượng: 1, dedicated.**

- Theo sizing, 1 replica là đủ, kể cả ở 5,000 req/s.
- Dedicated vì SLO 200 ms là ràng buộc vật lý: độ trễ dao động khi dùng chung GPU sẽ trực tiếp đẩy kiện vào làn thủ công.
- Điểm yếu: 1 GPU là single point of failure (failure mode 3).

**Chia sẻ.**

- MIG không áp dụng được: MIG chỉ có trên A100/H100, T4 không hỗ trợ.
- Nếu dùng chung với team khác: time-slicing (NVIDIA device plugin), kèm quota bằng Kueue.
- Đánh đổi: time-slicing không cô lập bộ nhớ hay độ trễ, nên p95 của mình tăng khi team khác chạy nặng. Đổi lại, chi phí giảm theo số team (mục 8a).

## 6. Manifest (đặt trong manifests/)

| File | Nội dung |
|---|---|
| [manifests/inference-deployment.yaml](manifests/inference-deployment.yaml) | Deployment GPU + Service, startup/readiness/liveness probe |
| [manifests/inference-autoscale.yaml](manifests/inference-autoscale.yaml) | KEDA ScaledObject theo `parcel_inference_queue_depth` |
| [manifests/ingest-deployment.yaml](manifests/ingest-deployment.yaml) | Deployment ingest, 4 process mỗi pod |

**readinessProbe chỉ đạt sau một batch warm-up.**

```yaml
readinessProbe:
  # ...
  periodSeconds: 5
  failureThreshold: 2
```

Batch đầu tiên trên GPU rất chậm (khởi tạo CUDA context, cuDNN autotune, cấp phát bộ nhớ). Nếu pod nhận traffic trước khi warm-up, cả batch đầu sẽ vượt SLO. Vì vậy pod chỉ ready sau khi đã chạy xong một batch warm-up.

**`maxUnavailable: 0` khi rollout.** Tầng GPU chỉ có 1 replica. Nếu maxUnavailable lớn hơn 0, rollout tắt pod cũ trước, gây 60 s không có inference, tức khoảng 120k kiện đi làn thủ công do chính mình deploy. Với maxUnavailable: 0, pod mới phải ready rồi pod cũ mới bị tắt. Cái giá: lúc rollout cần thêm 1 GPU tạm thời.

**`cooldownPeriod: 120`.** Giá trị này ≥ 2 × cold start (60 s). Nếu scale-down quá sớm rồi burst tiếp theo tới, pod mới lại mất 60 s, gây dao động (flapping). Đây cũng là logic scale-down của policy_queue trong S2: chỉ giảm khi mọi khuyến nghị trong cold_s giây gần nhất đều thấp hơn số worker hiện tại.

## 7. Khi nó hỏng

| # | Tình huống | Phát hiện | Phản ứng |
|---|---|---|---|
| 1 | Ánh sáng hoặc camera thay đổi ở một trạm (ca đêm, ống kính bẩn): ảnh bị lệch, model vẫn trả lời tự tin nhưng sai | Histogram lớp dự đoán và softmax confidence trung bình theo từng trạm, so với đường nền 7 ngày; cảnh báo khi lệch | Chuyển các kiện có confidence thấp của trạm đó sang làn thủ công, báo cho site, đưa ảnh của trạm vào tập huấn luyện lại |
| 2 | Burst lúc đổi ca vượt 2,000 req/s; hàng đợi tăng nhanh hơn mức một lần cold start hấp thụ được | Độ sâu hàng đợi inference và tuổi của ảnh cũ nhất trong hàng đợi > 100 ms (nửa ngân sách SLO) | Scale theo độ sâu hàng đợi, không theo CPU (S2: p95 190 s so với 2 s); batch GPU tăng dần về 256 nên thông lượng tăng mà không cần pod mới; vượt SLO thì chuyển sang làn thủ công |
| 3 | Node GPU bị thu hồi hoặc pod inference bị lên lịch lại: khoảng 60 s không có GPU | readinessProbe fail / số replica GPU ready = 0; consumer lag inference tăng | Hàng đợi giữ λ·T_cold = 2000 × 60 = 120k ảnh; trong lúc đó kiện vẫn đi làn thủ công; giữ image đã cache sẵn trên node pool GPU |
| 4 | Phiên bản model mới đổi nhãn (export lỗi, lỗi fp16) và phân loại sai | Shadow traffic: tỷ lệ dự đoán trùng khớp giữa bản mới và bản hiện tại < 98% (cùng ngưỡng với bench S1) | Chặn rollout và tự động rollback; luôn giữ phiên bản model trước đó đang chạy |
| 5 | Camera một trạm bẩn, lệch hoặc crop sai; trung bình toàn hệ thống che mất lỗi | Thống kê đầu vào theo station_id (độ sáng trung bình, độ tương phản) và tỷ lệ dự đoán confidence thấp, so với đường nền của chính trạm đó | Chuyển kiện của trạm đó sang làn thủ công, mở ticket bảo trì camera, các trạm khác không bị ảnh hưởng |
| 6 | DB hoặc result-writer chậm: nhãn đúng nhưng tới cửa gạt sau 200 ms | p95 end-to-end từ camera tới cửa gạt, lag topic kết quả, độ trễ ghi DB | Scale result-writer theo concurrency; gửi lệnh cửa gạt trước khi ghi DB (ghi DB thành async/best-effort); báo on-call DB |

Failure mode 1 và 5 là lỗi riêng của ứng dụng này: hệ thống không sập, mọi dashboard hạ tầng vẫn xanh, nhưng kiện vào sai làn. Vì vậy metric phát hiện phải nằm ở tầng nghiệp vụ (phân bố nhãn, confidence theo trạm), không phải ở tầng hạ tầng.

## 8. Chi phí và một phương án rẻ hơn

**Chi phí hiện tại:**

| Khoản | Tính | $/ngày |
|---|---|---:|
| GPU | 24 GPU-giờ × $0.35 | 8.40 |
| CPU | 14 vCPU × $0.035 × 24 | 11.76 |
| **Tổng** | | **≈ 20.16** |
| Theo request | 20.16 / 57,600 (nghìn request) | ≈ $0.00035 / 1,000 request |

GPU chỉ chiếm khoảng 42% chi phí, phần CPU còn đắt hơn.

**Các phương án rẻ hơn:**

- **(a) Dùng chung T4 bằng time-slicing.** GPU đang bận 8.5%. Nếu 4 team chia nhau, mỗi team trả khoảng $2.1/ngày, tiết kiệm $6.3/ngày (≈ 31% tổng). Cái giá: độ trễ dao động khi team khác chạy nặng.
- **(b) Dùng spot/preemptible T4,** rẻ hơn khoảng 65%. GPU còn $2.94/ngày, tiết kiệm $5.46/ngày. Cái giá: failure mode 3 xảy ra thường xuyên hơn, và hàng đợi bắt buộc phải giữ được 120k ảnh.
- **(c) Chạy inference trên CPU.** Bỏ GPU nghĩa là tiền xử lý lại quay về CPU, đúng nút thắt đã gặp ở S1. Cần benchmark X_cpu trước khi so với $8.4/ngày.

**Điểm hoà vốn của (b).**

Giả định:

- Mỗi lần bị thu hồi mất 60 s.
- Tải trung bình 667 req/s, nên mỗi lần có 667 × 60 ≈ 40,000 kiện đi làn thủ công.
- Chi phí xử lý thủ công X = $0.02/kiện (≈ 500 đ).

Chi phí mỗi lần thu hồi = 40,000 × $0.02 = $800.

Spot đắt hơn on-demand khi:

```
n × 800 > 5.46  →  n > 0.0068 lần/ngày, tức khoảng 1 lần mỗi 146 ngày
```

Ngay cả khi X chỉ là $0.001/kiện, hoà vốn vẫn ở khoảng 1 lần mỗi 7 ngày.

**Kết luận:** với 1 GPU duy nhất, spot không đáng. Spot chỉ hợp lý theo dạng lai: giữ 1 T4 on-demand làm nền và thêm replica spot cho phần dư. Phương án (a) là cách giảm chi phí an toàn hơn.
