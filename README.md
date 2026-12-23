# voxwm-lab

Mô hình đồ chơi exact (mọi số là `Fraction`, thư viện chuẩn thuần) về
**bản đồ voxel tường minh** cho world model: giữ chỉnh sửa sau chuyến đi
dài, tiến hoá vật lý ngoài khung hình có cổng giữ tĩnh, mở rộng không
gian có điều kiện hàng xóm, và render không trạng thái.

Lấy cảm hứng từ abstract của *VoxWM: A Self-Evolving Voxel World Model*
(arXiv:2612.37697, nộp 22/12/2026). Lab này **không tái lập** hệ thống,
benchmark hay số liệu của tác giả (LPIPS quay lại giảm 76–81%, giữ 100%
chỉnh sửa cấu trúc, IoU tiến hoá động tăng 3,4–4,4 lần là khẳng định của
tác giả). Mọi mô hình dưới đây do lab tự định nghĩa tường minh để đếm
được toàn bộ.

## Mô hình

- **Bộ nhớ**: bản đồ tường minh không giới hạn so cache chunk giới hạn
  (LRU/FIFO/LFU/Belady) so sinh lại không trạng thái từ prior. Chỉnh sửa
  ở chunk nhà, đi qua các chunk khác, rồi quay lại.
- **Cổng giữ tĩnh**: mỗi ô có điểm; tiến hoá khi điểm ≥ ngưỡng. Phân phối
  điểm tĩnh/động chồng lấp; đo false-evolve, true-evolve, IoU plug-in
  (tỉ số kỳ vọng số ô), trôi tích luỹ theo bước ngoài khung hình.
- **Mở rộng**: ô biên giữa hai chunk phải khớp; sinh độc lập so sinh có
  điều kiện hàng xóm.
- **Phụ trợ**: aliasing toạ độ giới hạn (modulo cửa sổ), nhấp nháy render
  không trạng thái so trôi render có trạng thái, xung đột ba bên ghi
  (người dùng / tiến hoá / sinh lại), chi phí lưu trữ (bản đồ đặc so
  delta chỉnh sửa thưa so cache).

## Phát hiện chính

1. **Giữ chỉnh sửa của cache là vách đá, không phải dốc.** LRU giữ chunk
   nhà khi và chỉ khi số chunk *phân biệt* chen giữa < dung lượng: cap 4
   giữ 100% ở 3 chunk, 0% ở 4 chunk. Chuyến đi ngẫu nhiên qua pool 32
   chunk: cap 16 giữ 100% ở độ dài 12, 98,96% ở 16, 61,65% ở 20, 16,46%
   ở 24, ~0% ở 40 — sụp trong khoảng một dung lượng bước. Sinh lại từ
   prior giữ 0% chỉnh sửa khác prior ở mọi độ dài. Bản đồ tường minh là
   cách duy nhất trong mô hình này mà retention không phụ thuộc chuyến đi.
2. **Chính sách cache không cứu được giới hạn dung lượng, và trung bình
   census che khác biệt thật.** Census 65.536 chuỗi (4 chunk, dài 8,
   cap 2): LRU/FIFO/LFU cùng hit-rate trung bình 39,58% dù khác nhau ở
   24,98–43,76% số chuỗi (đối xứng census), trong khi Belady tối ưu đạt
   48,01% và thắng LRU ở 57,75% chuỗi, chênh trung bình 8,43 điểm. Cap 1
   mọi chính sách bằng nhau; cap 3 khoảng cách Belady–LRU còn 3,38 điểm.
3. **Ngưỡng cổng tối ưu IoU ≠ ngưỡng tối ưu accuracy, thường xuyên.**
   Phân phối điểm chuẩn (tĩnh/động đối xứng, 80/20 ô): IoU tối ưu tại
   ngưỡng 2 (44,44%, false-evolve 20%, true-evolve 80%), accuracy tối ưu
   tại ngưỡng 3 (86,00% nhưng IoU 41,67%). Tiến hoá tất cả cho IoU đúng
   bằng tỉ lệ động 20,00%. Census 225 cặp phân phối điểm (lưới phần tư):
   **73,33%** cặp mà tập ngưỡng tối ưu IoU và tối ưu accuracy không giao
   nhau, và 46,67% cặp không ngưỡng nào thắng cả hai cổng tầm thường
   (tiến hoá hết / không tiến hoá) trên IoU. Chỉnh cổng theo accuracy là
   chỉnh sai mục tiêu trong đa số cảnh quan.
4. **Trôi ngoài khung hình bão hoà ở 50%, và IoU động sụp theo luỹ thừa.**
   Ô tĩnh bị lật với xác suất q mỗi bước: tỉ lệ đã đổi so ban đầu là
   (1−(1−2q)^T)/2 — q=1% cho 9,15% sau 10 bước, 31,79% sau 50, 49,12%
   sau 200; q=5% đã 32,57% sau 10 bước. Vật động phải dịch mỗi bước mà
   cổng chỉ bắn 80%: IoU đúng-vị-trí là 0,8^T — 32,77% sau 5 bước,
   10,74% sau 10, ~0% sau 50. Cổng tốt một bước vẫn thua tích luỹ nhiều
   bước; cần neo lại (re-observation) hoặc tiến hoá xác định từ trạng
   thái, không phải quyết định cổng độc lập từng bước.
5. **Độ lệch khi quay lại so ảnh chụp đóng băng phạt cả động lực đúng.**
   Cảnh 80 ô tĩnh/20 ô động, cổng ngưỡng 3, 10 bước: mô hình tiến hoá
   động đúng lệch 46,05% so snapshot gốc, mô hình đóng băng động chỉ
   lệch 26,05% — đúng 20 điểm chênh là phần động đã dịch đúng. Mất thêm
   10 ô chỉnh sửa cộng thẳng 10 điểm. Chỉ số kiểu LPIPS-quay-lại so
   khung gốc không tách được "quên" khỏi "sống đúng"; phải so với trạng
   thái thật hiện tại hoặc tách ô tĩnh/động/chỉnh sửa.
6. **Đường nối chunk là bài toán luỹ thừa theo chu vi.** Sinh độc lập
   khớp một ô biên 38,00% (Σ p_i² với p = 1/2, 3/10, 1/5): biên 4 ô khớp
   toàn bộ 2,09%, biên 8 ô 0,04%. Điều kiện hàng xóm r=0,95/ô cho biên
   16 ô chỉ 44,01% khớp toàn bộ; r=0,99 cho 85,15%, biên 32 ô còn
   72,50%. Muốn đường nối vô hình ở chunk lớn cần r tiến 1 theo chu vi,
   không phải hằng số "khá tốt".
7. **Delta chỉnh sửa thắng bản đồ đặc cho tới khi chỉnh sửa dày đặc.**
   1.000 chunk × 4.096 ô × 4 bit = 16.384.000 bit đặc; 5.000 chỉnh sửa ×
   32 bit = 160.000 bit delta (1/102); cache 16 chunk = 262.144 bit.
   Delta chỉ thua khi vượt 512.000 chỉnh sửa. Lưu thưa ô có vật (20
   bit/ô) thắng đặc khi mật độ < 20,00%. Giữ một chunk đáng giá khi xác
   suất quay lại vượt chi-phí-lưu/phạt-sinh-lại (1% khi phạt gấp 100 lần
   chi phí) — bản đồ không giới hạn rẻ chính vì delta + prior, không
   phải vì lưu mọi ô.
8. **Render không trạng thái đổi trôi lấy nhấp nháy; xung đột ghi cần
   ưu tiên tường minh.** Lỗi render e/ô: hai khung của cùng bản đồ khác
   nhau 2e(1−e) (e=10% → 18,00% nhấp nháy) nhưng không tích luỹ; render
   có trạng thái sai dần tới 50% (e=10%: 44,63% sau 10 khung). Census 6
   thứ tự ba bên ghi một ô: last-writer-wins giữ chỉnh sửa người dùng
   33,33%, cổng-ưu-tiên 50,00%, chỉnh sửa dính (sticky trong bản đồ)
   100%. Toạ độ giới hạn modulo cửa sổ alias 5,88% cặp vị trí ở 256 vị
   trí/cửa sổ 16 — địa chỉ tường minh không giới hạn xoá hẳn lớp lỗi này.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 -m benchmarks.bench             # 8 bảng
```

## English summary

Exact rational toy models (stdlib only, all numbers `Fraction`) of an
explicit voxel world model, inspired by the VoxWM abstract
(arXiv:2612.37697) without reproducing its system or benchmarks. Findings:
bounded chunk-cache edit retention is a cliff in the number of distinct
intervening chunks (capacity 16: 100% at excursion length 12, 16.46% at
24); LRU/FIFO/LFU tie on census mean hit rate (39.58%) while Belady
reaches 48.01%; the IoU-optimal static-preservation gate threshold
differs from the accuracy-optimal one in 73.33% of a 225-pair census;
static drift saturates at 50% as (1-(1-2q)^T)/2 and dynamic IoU decays
as 0.8^T; revisit mismatch against a frozen snapshot penalises correct
dynamics by exactly the dynamic share; seam consistency decays
exponentially in border length; edit-delta storage beats a dense map
until 512,000 edits per 1,000 chunks; stateless rendering trades drift
for flicker 2e(1-e).

## Giấy phép

MIT.
