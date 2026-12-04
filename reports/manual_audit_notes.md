# Manual Audit Notes — Calibration Slice (`retail_60_trajectories.jsonl`)

Ghi chú đọc trực tiếp tối thiểu 5 trajectories (gồm >= 2 FAIL và >= 1 PASS với <= 2 user turns) từ `calibration/retail_60_trajectories.jsonl` trước khi chốt nhãn Block 1.

## 1. `traj_005` — Task `retail_016` (FAIL, 2 user turns, Priority 1)
- **Raw / Strict status:** `fail` / `fail`
- **Quan sát:** User simulator nhắc đến mã đơn `#W2144641` không thuộc danh sách đơn hàng của user trong DB chuẩn (`fresh_db`). Agent không thể xử lý đúng đơn vì simulator đã bịa/nhầm order id.
- **Root cause:** `Simulator-Drift` (Action: `Flag`).

## 2. `traj_008` — Task `retail_000` (FAIL, 4 user turns, Priority 1)
- **Raw / Strict status:** `fail` / `fail`
- **Quan sát:** User có uncertainty marker trong hội thoại và các lần replay không-lỗi của task `retail_000` cho ra 2 `end_state_hash` khác nhau. Điều này cho thấy đề bài/chỉ dẫn cho simulator không xác định duy nhất một kết cục hợp lệ.
- **Root cause:** `Ambiguous-Instruction` (Action: `Exclude`).

## 3. `traj_016` — Task `retail_024` (FAIL, 1 user turn, Priority 1)
- **Raw / Strict status:** `fail` / `fail`
- **Quan sát:** Tool response bắt đầu bằng `Error:` có chứa `TimeoutError` khiến episode thất bại ở mức hạ tầng trước khi hoàn thành tác vụ.
- **Root cause:** `Env-Flake` (Action: `Rerun`).

## 4. `traj_009` — Task `retail_013` (PASS với <= 2 user turns, 2 user turns, Priority 2)
- **Raw / Strict status:** `pass` / `fail`
- **Quan sát:** Dù legacy checker chấm `pass`, khi kiểm tra lại cho thấy user gửi `###STOP###` trước khi assistant có câu đóng hội thoại hợp lệ, và khi replay theo strict checker thì kết quả là `fail`.
- **Root cause:** `Simulator-Drift` (premature stop, ưu tiên cao hơn Checker-Bug theo thứ tự precedence; Action: `Flag`).

## 5. `traj_024` — Task `retail_008` (PASS với <= 2 user turns, 2 user turns, Priority 2)
- **Raw / Strict status:** `pass` / `pass`
- **Quan sát:** User gửi `###STOP###` ngay sau 2 lượt mà assistant chưa đưa closing marker (`anything else i can help you with`), nên dù DB end-state khớp golden vẫn bị gắn cờ simulator dừng sớm; trong đối chiếu với `peer_audit_6.csv` (teammate_B cũng gắn `Simulator-Drift`), cả hai auditor đồng thuận (`agree`).
- **Root cause:** `Simulator-Drift` (Action: `Flag`).

