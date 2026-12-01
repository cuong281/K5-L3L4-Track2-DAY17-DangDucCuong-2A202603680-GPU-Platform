
# FINDINGS · S2

## 1. Dự đoán so với số đo (n_workers = 4)

Speed-up được tính bằng:

`Speed-up = Sequential time / Parallel time`

| Việc | Chế độ | Dự đoán (×) | Đo được (×) | Thực tế so với dự đoán |
|---|---|---:|---:|---|
| W1 | threads | 5.0 | 1.02 | Thấp hơn nhiều |
| W1 | processes | 2.0 | 2.04 | Đoán đúng |
| W1 | async | 6.0 | 1.01 | Thấp hơn nhiều |
| W2 | threads | 5.0 | 3.73 | Thấp hơn |
| W2 | processes | 2.0 | 2.40 | Cao hơn một chút |
| W2 | async | 6.0 | 1.01 | Thấp hơn nhiều |
| W3 | threads | 3.0 | 4.22 | Cao hơn |
| W3 | processes | 5.0 | 3.58 | Thấp hơn |
| W3 | async | 1.0 | 4.16 | Cao hơn rất nhiều |

### Giải thích kết quả

- **W1 – threads:** W1 là workload CPU-bound, phần lớn xử lý Python cần GIL. Vì vậy, nhiều threads không thể thực thi đồng thời các đoạn Python bytecode trên nhiều core, khiến speed-up chỉ khoảng 1.02×.

- **W1 – processes:** Processes có thể chạy trên nhiều CPU core độc lập, không bị giới hạn bởi GIL giữa các process. Speed-up đạt 2.04×, gần với dự đoán 2.0×.

- **W1 – async:** Async không giúp ích cho workload CPU-bound. Code tính toán trong coroutine không có `await` (theo `measure.py:40-43`), nên coroutine không nhường quyền điều khiển cho task khác trong lúc tính toán. Kết hợp với GIL, speed-up chỉ đạt 1.01×.

- **W2 – threads:** Threads đạt 3.73× vì `hashlib` nhả GIL khi băm dữ liệu lớn (trên 2047 bytes trong một lần gọi constructor hoặc `update`). Nhờ đó, các threads có thể thực hiện phần tính toán hash đồng thời hiệu quả hơn dự kiến.

- **W2 – processes:** Processes đạt 2.40×, cao hơn dự đoán 2.0×. Tuy nhiên, chi phí `spawn` và quản lý process khá lớn khi tổng thời gian tuần tự chỉ khoảng 1.33 giây, làm giảm lợi thế của multiprocessing so với threads.

- **W2 – async:** Async không phù hợp với tác vụ checksum vì đây là công việc tính toán, không có thời gian chờ I/O đáng kể. Speed-up chỉ đạt 1.01×.

- **W3 – threads:** W3 là workload I/O-bound, threads có thể tiếp tục xử lý các tác vụ khác trong lúc một thread chờ remote response. Vì vậy, speed-up đạt 4.22×, cao hơn dự đoán 3.0×.

- **W3 – processes:** Processes đạt 3.58× nhưng thấp hơn dự đoán 5.0× do overhead khởi tạo và giao tiếp giữa các process.

- **W3 – async:** Async đạt 4.16× vì có thể quản lý nhiều tác vụ I/O đang chờ mà không cần tạo một thread riêng cho từng tác vụ. Kết quả cao hơn nhiều so với dự đoán 1.0×.

### Giới hạn dự đoán

Với `n_workers = 4`, speed-up lý tưởng thường không vượt quá 4× nếu mỗi worker sử dụng một core và không có lợi thế đặc biệt từ overhead hoặc khác biệt trong phép đo. Vì vậy, các dự đoán 5.0× và 6.0× là quá lạc quan.

W3 threads đo được 4.22×, nhỉnh hơn giới hạn lý tưởng 4×. Đây có thể là ảnh hưởng của sai số benchmark và khác biệt overhead giữa lần chạy tuần tự và song song, không nên hiểu rằng hiệu suất thực tế luôn mở rộng vượt tuyến tính.

---

## 2. Amdahl: hệ số s cho W1 · processes

Sử dụng dữ liệu từ `scale_w1_processes.json`, không sử dụng một điểm đo matrix đơn lẻ.

Thời gian chạy với 1 worker:

`T(1) = 2.0303 s`

Công thức speed-up:

`S(n) = T(1) / T(n)`

| Workers (n) | Thời gian T(n) (s) | Speed-up S(n) |
|---:|---:|---:|
| 1 | 2.0303 | 1.00× |
| 2 | 1.1388 | 1.78× |
| 4 | 0.7175 | 2.83× |
| 8 | 0.6149 | 3.30× |

Theo định luật Amdahl:

`S(n) = 1 / [s + (1-s)/n]`

Trong đó:
- `s`: tỷ lệ công việc tuần tự.
- `1-s`: tỷ lệ công việc có thể song song hóa.
- `n`: số workers.

Fit mô hình Amdahl trên cả ba điểm n = 2, 4, 8, sử dụng T(1) làm mốc chuẩn, thu được:

- `s ≈ 0.167` (16.7%).
- Phần có thể song song hóa: `1 - s ≈ 0.833` (83.3%).
- Giới hạn speed-up lý thuyết: `1/s ≈ 6×`.

### Nhận xét

Nếu tính riêng hệ số s từ từng điểm đo, kết quả xấp xỉ:

| Workers | Speed-up | s ước tính |
|---:|---:|---:|
| 2 | 1.78× | 0.12 |
| 4 | 2.83× | 0.14 |
| 8 | 3.30× | 0.20 |

Hệ số s tăng khi số workers tăng, cho thấy phần overhead thực tế không cố định như giả định đơn giản của Amdahl.

Một số nguyên nhân có thể giải thích hiện tượng này:

- **Process spawn:** Khi tăng số process, chi phí tạo và khởi tạo process cũng tăng.
- **Giới hạn CPU:** Máy có 12 logical CPUs nhưng số core vật lý có hạn; tăng workers không đồng nghĩa với tăng tuyến tính năng lực xử lý.
- **CPU frequency:** Khi nhiều core cùng hoạt động, tốc độ turbo của CPU có thể giảm.
- **Overhead điều phối:** Nhiều process hơn làm tăng chi phí lập lịch, giao tiếp và chia sẻ công việc.

Do đó, tăng workers từ 4 lên 8 vẫn cải thiện tốc độ, nhưng mức cải thiện đã giảm rõ rệt. Amdahl cho thấy tiềm năng song song hóa còn tồn tại, nhưng overhead thực tế khiến hiệu quả tăng thêm không còn tuyến tính.

---

## 3. Policy A (CPU) và Policy B (Queue)

Phần này so sánh hai chính sách autoscaling:

- **Policy A – CPU:** Scale worker dựa trên mức sử dụng CPU, tương tự cơ chế HPA.
- **Policy B – Queue:** Scale worker dựa trên độ dài hàng đợi hoặc lượng công việc đang chờ xử lý.

### Kết quả benchmark

| Chỉ số | Policy A (CPU) | Policy B (Queue) |
|---|---:|---:|
| p95 wait | 190 s | 2 s |
| Vi phạm SLO 2 s | 94% | 0.6% |
| Worker-giây | 276 | 350 |
| Chi phí (worker-giây + 0.2 × late) | 40,510.6 | 352.6 |
| Số lần scale | 0 | 9 |

### Vì sao Policy A không scale lần nào?

Policy A theo dõi CPU utilization và chỉ scale khi CPU vượt ngưỡng 60%.

Tuy nhiên, workload trong bài toán chủ yếu là I/O-bound. Worker có thể bận xử lý request và chờ I/O gần như liên tục, nhưng CPU chỉ sử dụng khoảng 15%.

Do CPU utilization vẫn thấp hơn ngưỡng 60%, Policy A không nhận diện được tình trạng quá tải. Vì vậy, dù hàng đợi tăng và p95 wait lên tới 190 giây, hệ thống vẫn không scale worker lần nào.

Điều này cho thấy CPU utilization không phải tín hiệu phù hợp để phát hiện quá tải đối với workload I/O-bound.

### Policy B sử dụng tín hiệu gì và đánh đổi điều gì?

Policy B theo dõi queue depth, tức số lượng công việc đang chờ xử lý trong hàng đợi. Khi hàng đợi tăng, policy chủ động tăng số worker để xử lý backlog.

So với Policy A:

- Worker-giây tăng từ 276 lên 350, tức tốn thêm 74 worker-giây.
- Số lần scale tăng từ 0 lên 9.
- p95 wait giảm từ 190 giây xuống 2 giây.
- Tỷ lệ vi phạm SLO giảm từ 94% xuống 0.6%.

Policy B chấp nhận sử dụng thêm tài nguyên để giảm thời gian chờ. Theo kết quả benchmark, lượng thời gian chờ cộng dồn của các task giảm khoảng 200.000 task-giây.

Vì vậy, dù tốn thêm worker-giây, Policy B giảm đáng kể chi phí tổng thể theo công thức đánh giá:

`Cost = worker-seconds + 0.2 × late`

Kết quả chi phí giảm từ 40,510.6 xuống 352.6.

### Liên hệ với S1: ảnh hưởng của T_cold

Trong S1, thời gian khởi tạo model đo được là:

`T_cold = 0.201674 s ≈ 0.2 s`

Giá trị này được sử dụng trong S2 để mô phỏng thời gian chờ khi khởi tạo worker mới.

Nếu `T_cold` tăng lên 40 giây, worker mới sẽ mất nhiều thời gian hơn để sẵn sàng xử lý công việc. Điều này có thể làm giảm hiệu quả scale-out của Policy B, đặc biệt khi backlog tăng nhanh.

Tuy nhiên, kết quả kiểm thử với `T_cold` thay đổi từ 10 đến 40 giây cho thấy Policy B vẫn có chi phí thấp hơn Policy A ở tất cả các seed được thử nghiệm.

Điều này cho thấy Policy B vẫn có lợi thế trong các tình huống khởi tạo worker chậm, dù mức độ hiệu quả có thể giảm khi `T_cold` tăng.

### Kết luận

Policy A không phù hợp với workload I/O-bound trong bài benchmark vì CPU utilization thấp không phản ánh được tình trạng hàng đợi đang quá tải.

Policy B phù hợp hơn vì sử dụng queue depth làm tín hiệu autoscaling trực tiếp. Dù cần thêm tài nguyên và có độ trễ khởi tạo worker, Policy B giảm đáng kể thời gian chờ, tỷ lệ vi phạm SLO và tổng chi phí theo mô hình đánh giá của bài toán.
