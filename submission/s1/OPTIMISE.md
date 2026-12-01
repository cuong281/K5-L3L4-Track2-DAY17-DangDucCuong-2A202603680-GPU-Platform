
# OPTIMISE · S1

> Với mỗi tag: nút thắt mình thấy → mình đổi gì → số trước/sau → vì sao.
> Số liệu lấy từ `python run.py s1 report` và `results/s1/bench_*.json`.

## baseline

Profile cho thấy mỗi step mất 6.1 ms để chờ dữ liệu và 18.3 ms cho move + compute. Self CPU là 1.227 s, cao khoảng 2.75 lần Self CUDA (0.446 s), cho thấy CPU mới là nút thắt chính vì phải chuẩn bị dữ liệu và gửi kernel xuống GPU, khiến GPU chưa được khai thác hết. Kernel nặng nhất là `volta_sgemm` (FP32), nên mình tiếp tục tìm cách tối ưu quá trình tính toán và giảm overhead phía CPU.

## amp

Mình thử AMP bằng `autocast fp16` kết hợp `GradScaler` vì kernel `volta_sgemm` đang chạy FP32, có thể tận dụng Tensor Cores trên T4. Train throughput tăng từ 678 lên 770 img/s (1.14×), inference tăng từ 1851 lên 1893 img/s (1.02×), nhưng p95 tăng từ 3.70 lên 4.21 ms và agreement vẫn là 1.000. Batch size 16 còn nhỏ, CPU vẫn là nút thắt nên lợi ích FP16 chưa thể hiện rõ; overhead autocast và các kernel chuyển đổi kiểu dữ liệu còn làm kết quả kém hơn về latency.

## infer-batch

Mình tăng `INFER_BATCH` từ 16 lên 256 để GPU xử lý nhiều ảnh hơn trong mỗi lần gọi inference. Throughput tăng từ 1851 lên 2897 img/s (1.57×), nhưng p95 tăng từ 3.70 lên 12.47 ms vì mỗi lần gọi `infer_step` phải tính toán 256 ảnh thay vì 16 ảnh. CPU/PIL preprocessing vẫn là nút thắt: 6.1 ms cho 16 ảnh tương đương khoảng 0.38 ms/ảnh, tạo ra trần throughput ước tính khoảng 2600 img/s, khá gần mức benchmark 2897 img/s.

## gpu-preproc

Mình chuyển resize và normalize từ CPU sang GPU, đồng thời để Dataset trả về ảnh `uint8` kích thước 32×32 thay vì ảnh FP32 đã xử lý kích thước 64×64. Train throughput tăng từ 678 lên 957 img/s (1.41×), inference tăng từ 2897 lên 23960 img/s (12.9×), p95 giảm từ 12.47 xuống 9.34 ms; agreement giảm nhẹ còn 0.994 do khác biệt trong quá trình resize và normalize. Dữ liệu truyền vào GPU nhỏ hơn 16 lần vì ảnh 32×32 có số pixel ít hơn 4 lần so với 64×64, đồng thời `uint8` chỉ chiếm 1 byte/pixel thay vì 4 byte/pixel của FP32.

## noitem

Mình loại bỏ `.item()` ở mỗi training step vì thao tác này buộc CPU phải đồng bộ và chờ GPU hoàn thành kết quả. Trước khi sửa, `.item()` gây đồng bộ 625 lần mỗi epoch; sau khi sửa chỉ còn 7 lần. Train throughput tăng từ 957 lên 1028 img/s (1.52× so với baseline), p95 giảm từ 9.34 xuống 8.79 ms; inference từ 23960 lên 24385 img/s chỉ là chênh lệch do nhiễu đo vì code inference không thay đổi.

## train-batch64

Mình tăng `BATCH_SIZE` từ 16 lên 64 để tận dụng GPU hiệu quả hơn và giảm overhead trên mỗi ảnh. Trước khi benchmark chính thức, mình chạy thử batch 32 và batch 64 để kiểm tra loss_tail_mean, lần lượt đạt 1.704 và 1.650, đều thấp hơn ngưỡng chấp nhận 2.184 (= 1.15 × baseline 1.899). Kết quả chính thức đạt 3500 train img/s (5.16× baseline), 23662 inference img/s (12.8× baseline), p95 là 9.54 ms và agreement là 0.998; loss_tail_mean tốt hơn baseline vì baseline có loss tăng vọt lên 3.4–3.7 tại step 100, trong khi batch lớn giúp quá trình training ổn định hơn trong lần thử nghiệm này.

## Thay đổi không giúp gì

AMP giúp tận dụng FP16 nhưng kết quả tại batch size 16 chưa cho thấy cải thiện đáng kể: train chỉ tăng 1.14×, inference tăng 1.02× và p95 còn tăng từ 3.70 lên 4.21 ms. Tuy nhiên, mình vẫn giữ AMP trong code và cấu hình cuối cùng vì ở thời điểm thử nghiệm batch 16, CPU mới là nút thắt chính nên chưa thể đánh giá đầy đủ lợi ích của AMP trên batch lớn. Muốn kết luận AMP có thực sự cải thiện hiệu năng ở batch 64 hay không thì cần benchmark riêng, nhưng mình chưa thực hiện phép đo đó.

## Tag được export

Mình chọn `train-batch64` làm tag export vì đây là cấu hình có train throughput cao nhất (3500 img/s), inference đạt 23662 img/s và agreement đạt 0.998, đồng thời loss_tail_mean là 1.650, thấp hơn baseline 1.899 và nằm trong ngưỡng cho phép. Tag này vẫn kế thừa AMP từ các bước trước, kết hợp GPU preprocessing, loại bỏ `.item()` không cần thiết và tăng batch size lên 64. Throughput inference chính thức 23662.3146 img/s được sử dụng làm `X_gpu_img_s` trong Section 3; thời gian khởi tạo model `T_cold_s` là 0.201674 s, được lấy từ kết quả đo S1 để làm bằng chứng cho thiết kế triển khai.
