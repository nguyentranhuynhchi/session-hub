# Session Hub

**Session Hub** là công cụ quản lý tập trung nhiều tài khoản **Kaggle** và **Google Colab (Headless ADC)** trên cùng một giao diện Cloud Console gọn nhẹ, đi kèm **1 MCP Server duy nhất** cho **Antigravity** và bộ lệnh terminal (`session-hub`).

Thành viên trong nhóm **không cần mở VS Code, không cần clone repo, không cần cài Docker hay `gcloud`** — chỉ cần gõ **2 lệnh trong CMD** để bật giao diện Web/App và tự động kết nối Antigravity.

---

## Tính năng chính

| Nhóm tính năng | Chi tiết |
| :--- | :--- |
| **Quản lý đa tài khoản Kaggle & Colab** | Lưu mã hóa **Fernet** tại chỗ (`~/.session-hub/hub.db`), chạy cô lập từng tài khoản bằng thư mục cấu hình tạm nên nhiều tài khoản không bao giờ đụng nhau. |
| **Colab Headless (không cần giữ tab trình duyệt)** | Thêm tài khoản Colab bằng nút **Sign in with Google** ngay trên Web (1 lần duy nhất) → tự lấy email & lưu ADC refresh token → chạy `T4 / L4 / A100 / H100 / CPU` qua `google-colab-cli --auth adc` hoàn toàn không cần mở trình duyệt Colab. |
| **Số liệu Quota & Điện toán thật realtime** | • **Kaggle:** đồng bộ trực tiếp từ API `/api/v1/kernels/quota` (`giờ đã dùng / tổng quota tuần`, ngày reset).<br>• **Colab:** đồng bộ trực tiếp từ `colab usage` (`CU balance`, tốc độ đốt `CU/hr`, số phiên `Active assignments` đang bật trên Cloud). |
| **Theo dõi phiên & loại tài nguyên** | Hiển thị rõ số slot đang dùng (`0/2`, `1/2`, `2/2`) và loại tài nguyên thực tế của từng phiên (`CPU`, `T4`, `A100`, `RTX Pro 6000`...), kèm xem log trực tiếp & cảnh báo kẹt hàng đợi Kaggle $\ge$ 15 phút. |
| **1 MCP duy nhất cho Antigravity** | Tự động ghi vào `~/.gemini/config/mcp_config.json` (không ghi đè các MCP khác), cho phép prompt tiếng Việt trong Antigravity để kiểm tra tài khoản rảnh, đẩy code train, đọc log và tải kết quả về. |
| **Chia sẻ nhóm an toàn bằng `.hubpack`** | Xuất/nhập toàn bộ danh sách tài khoản ra **1 file mã hóa bằng mật khẩu** (`PBKDF2-SHA256` + `Fernet`) để gửi qua Zalo/Telegram nội bộ — tuyệt đối không bao giờ đẩy key lên GitHub. |
| **Hướng dẫn trực quan tích hợp sẵn** | Tích hợp sẵn mục **New user setup** và **Add account guide** (`Add Colab` / `Add Kaggle`) kèm ảnh minh họa phóng to ngay trong giao diện. |

---

## Cài đặt & chạy nhanh trong 2 lệnh CMD (Khuyên dùng)

> **Yêu cầu duy nhất:** Máy đã cài Python $\ge$ 3.10. Không cần clone repo, không cần Docker, không cần `gcloud`.

```bash
# 1. Cài đặt (chỉ làm 1 lần duy nhất)
pip install git+https://github.com/nguyentranhuynhchi/session-hub.git

# 2. Khởi chạy (tự hỏi tên lần đầu + tự gắn MCP Antigravity + tự mở Web)
session-hub
```

Muốn mở dạng **cửa sổ App desktop riêng** (không thanh địa chỉ trình duyệt):
```bash
session-hub --app
```

Cập nhật bản mới sau này:
```bash
pip install --upgrade git+https://github.com/nguyentranhuynhchi/session-hub.git
```

---

## Bộ lệnh Terminal (`session-hub`)

| Lệnh | Mô tả | Ví dụ |
| :--- | :--- | :--- |
| **`session-hub`** *(hoặc `session-hub start`)* | Khởi chạy server cục bộ, tự sinh token lưu ở `~/.session-hub/`, tự gắn MCP cho Antigravity và tự mở giao diện Console. | `session-hub`<br>`session-hub --app`<br>`session-hub --user quan --port 8080` |
| **`session-hub status`** | Xem nhanh bảng tất cả tài khoản Kaggle/Colab, quota/CU và số phiên đang chạy ngay trong CMD. Thêm `--sync` để kéo số liệu mới nhất từ Kaggle & Google. | `session-hub status`<br>`session-hub status --sync` |
| **`session-hub mcp`** | Ghi hoặc cập nhật lại file `~/.gemini/config/mcp_config.json` của Antigravity (khi muốn đổi `--user` hoặc trỏ sang Server chung). | `session-hub mcp --user quan`<br>`session-hub mcp --url https://ubuntu22.tailxxxx.ts.net --token <TOKEN> --user quan` |
| **`session-hub export`** | Xuất toàn bộ tài khoản Kaggle/Colab đã add ra 1 file `.hubpack` mã hóa bằng mật khẩu để chia sẻ nội bộ nhóm. | `session-hub export team_pool.hubpack` |
| **`session-hub import`** | Nạp nhanh toàn bộ tài khoản từ file `.hubpack` của nhóm vào máy mới trong 3 giây. | `session-hub import team_pool.hubpack --overwrite` |
| **`session-hub run`** | Đẩy trực tiếp 1 script Python lên tài khoản Kaggle hoặc Colab rảnh ngay từ terminal (hỗ trợ gắn dataset, tắt mạng cho RTX Pro 6000 và tự đóng gói repo hiện tại qua `--repo`). | `session-hub run train.py --provider colab --gpu T4`<br>`session-hub run run.py -s acc_1 --gpu RtxPro6000 --no-internet -d nguyntrnhunhch/myoseg-full-data --repo ./MyoSeg` |

Xem đầy đủ tùy chọn của từng lệnh bằng `--help`:
```bash
session-hub --help
session-hub start --help
session-hub run --help
```

---

## Các công cụ MCP gắn tự động vào Antigravity

Sau khi chạy `session-hub` (hoặc `session-hub mcp`), Antigravity tự động có sẵn 8 công cụ từ server `session-hub`:

| MCP Tool | Công dụng |
| :--- | :--- |
| `list_sessions` | Liệt kê tất cả tài khoản Kaggle & Colab, trạng thái, quota/CU, số slot đang dùng và cảnh báo queue. |
| `get_session_status` | Xem chi tiết trạng thái & các phiên gần đây của 1 tài khoản cụ thể. |
| `run_on_session` | Đẩy script Python lên tài khoản chỉ định (hoặc tự chọn tài khoản rảnh); hỗ trợ chọn GPU (`T4`, `L4`, `A100`, `H100`, `RtxPro6000`, `CPU`), đọc file từ đĩa (`script_path`), tự đóng gói & nhúng repo local (`repo_path`, `repo_exclude` → giải nén vào `SESSION_HUB_REPO_DIR`), gắn `dataset_sources` và tắt mạng (`enable_internet=false`) cho Kaggle RTX Pro 6000. |
| `list_jobs` | Liệt kê các phiên đang chạy / gần đây. |
| `get_job_logs` | Đồng bộ trạng thái mới nhất và đọc log stdout/stderr của 1 job. |
| `download_job_outputs` | Tải file kết quả từ Kaggle (hoặc liệt kê output Colab) kèm xem trước các file JSON/text nhỏ. |
| `cancel_or_release_session` | Dừng phiên đang chạy và giải phóng slot của tài khoản. |
| `get_colab_adc_help` | Trả về lệnh tham khảo nếu muốn lấy Google ADC thủ công qua `gcloud`. |

Ví dụ prompt trực tiếp trong Antigravity:
> *"Dùng `session-hub` kiểm tra tài khoản nào đang rảnh, sửa `lr=1e-4` trong `train.py` rồi đẩy chạy GPU trên `colab-01`. Xong thì đọc log và tải `metrics.json` về giúp tôi."*

---

## Thêm tài khoản Kaggle & Google Colab

1. **Thêm Google Colab (15 giây — không cần `gcloud`, không cần mở tab Colab):**
   * Bấm **`+ Add account`** → chọn **`Colab`** → đặt tên (vd `colab-01`) → bấm **`Sign in with Google`**.
   * Đăng nhập Google → bấm **Allow** → bấm **Copy** mã xác nhận → dán vào ô **Step 2** → bấm **`Add account`**.
2. **Thêm Kaggle:**
   * Vào [kaggle.com/settings/api](https://www.kaggle.com/settings/api) → bấm **`Create Legacy API Key`** → tải `kaggle.json` (hoặc tạo Access Token `KGAT_...`).
   * Bấm **`+ Add account`** → chọn **`Kaggle`** → điền tên gọi, `username` và `key`/`KGAT_...` → bấm **`Add account`**.

*(Chi tiết có ảnh minh họa từng bước ngay trong mục **Add account guide** trên giao diện Console.)*

---

## Tùy chọn triển khai bằng Docker (cho máy chủ Ubuntu 24/24)

Nếu muốn chạy 1 Server tập trung 24/24 trên VPS Ubuntu (kèm Tailscale):

```bash
git clone https://github.com/nguyentranhuynhchi/session-hub.git
cd session-hub
cp .env.example .env
# Sửa HUB_ACCESS_TOKEN trong .env thành chuỗi bí mật của bạn
docker compose up -d --build
```

---

## Bảo mật dữ liệu

* Toàn bộ dữ liệu nhạy cảm (`.env`, `data/`, `*.db`, `.fernet.key`, `*.hubpack`, `kaggle.json`) đã được chặn trong `.gitignore` — **tuyệt đối không commit key lên GitHub**.
* Khi chạy bằng CLI `session-hub`, toàn bộ cơ sở dữ liệu và khóa mã hóa được lưu cục bộ tại `~/.session-hub/`.
* Khi cần chuyển danh sách tài khoản cho thành viên trong nhóm, luôn dùng **`session-hub export`** (mã hóa bằng mật khẩu) và gửi qua kênh nội bộ riêng.

---

## Kiểm thử (Development)

```bash
pip install -e ".[dev]"
pytest -v
```
