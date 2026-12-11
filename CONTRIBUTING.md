# 🤝 Hướng Dẫn Đóng Góp Dự Án (CONTRIBUTING GUIDE)

Chào mừng các thành viên và cộng tác viên đến với dự án **Context-Aware Waste Detection & Ontological Recycling Advisory System** *(Tác tử AI Nhận diện Rác thải & Tư vấn Tái chế dựa trên Bản thể học Ngữ cảnh)* — đồ án học phần **Nhập môn Trí tuệ Nhân tạo (IT3160 - HUST)**.

Tài liệu này quy định quy chuẩn làm việc nhóm, cấu trúc nhánh Git, tiêu chuẩn mã nguồn và kiểm thử nhằm giúp nhóm 5 thành viên phối hợp hiệu quả, hạn chế xung đột mã nguồn (*merge conflicts*) và duy trì tính đồng bộ giữa tầng Thị giác (**YOLOv12n**) và tầng Tri thức (**BFO 2020 Ontology**).

---

## 🎯 1. Phân Công Vai Trò & Phạm Vi Phụ Trách

Mỗi thành viên chịu trách nhiệm chính ở một phân hệ để đảm bảo tính mô-đun và tránh chỉnh sửa chồng chéo:

| Thành viên | Vai trò Kỹ thuật | Khu vực / Tệp phụ trách chính |
| :--- | :--- | :--- |
| **Đinh Việt Dũng** | **System Architect & Lead** | Quản lý repo, `PROJECT_CONTEXT.md`, `README.md`, `CONTRIBUTING.md`, thiết kế bản thể học `knowledge/waste_bfo.owl` |
| **Trần Tuán Anh** | **Data Engineer** | Tiền xử lý bộ dữ liệu 7.288 ảnh (*Dipo et al., 2025*), `scripts/remap_labels.py` (quy hoạch 16 $\rightarrow$ 6 lớp BFO & chuẩn hóa BBox) |
| **Nguyễn Đức Cường** | **ML Engineer** | `notebooks/train_yolov12_colab.ipynb`, `train.py`, huấn luyện YOLOv12n, xuất trọng số `models/best.pt` và `models/metrics/` |
| **Trác Văn An** | **Knowledge Engineer** | `knowledge/waste_rules.py`, tích hợp `owlready2`, hiện thực hóa logic suy diễn BFO $(a, b, c)$ và cổng an toàn PEAS |
| **Đoàn Minh Đức** | **UI/UX & Integration** | `app.py` (Streamlit 3 Tabs), tích hợp `best.pt` với `waste_rules.py`, cảm biến ngữ cảnh từng vật thể và kiểm thử kịch bản demo |

---

## 🌿 2. Quy Trình Làm Việc Với Git & GitHub (Git Workflow)

### 2.1. Cấu trúc Nhánh (Branching Model)
* `main`: Nhánh ổn định nhất, dùng cho bản phát hành chính thức, nộp đồ án và chạy demo. Không commit trực tiếp lên nhánh này.
* `dev`: Nhánh tích hợp chung của cả nhóm. Mọi tính năng hoặc bản sửa lỗi sau khi kiểm tra cục bộ sẽ được tạo Pull Request để gộp vào đây.
* `feature/<tên-tính-năng>`, `fix/<tên-lỗi>` hoặc nhánh cá nhân (vd: `Dung`): Nhánh làm việc riêng cho từng tính năng hoặc thành viên.

**Ví dụ đặt tên nhánh chuẩn:**
* `feature/bfo-owl-reasoning`
* `feature/per-object-context-ui`
* `fix/sensor-gate-threshold`
* `docs/update-benchmark-metrics`

### 2.2. Các Bước Làm Việc Chuẩn (Step-by-Step)

1. **Đồng bộ mã nguồn mới nhất từ `dev`:**
   ```bash
   git checkout dev
   git pull origin dev
   ```
2. **Tạo nhánh mới từ `dev`:**
   ```bash
   git checkout -b feature/ten-tinh-nang
   ```
3. **Chỉnh sửa và kiểm thử cục bộ** (xem Mục 5.3 trước khi commit).
4. **Commit theo chuẩn Conventional Commits:**
   ```bash
   git add .
   git commit -m "feat(reasoning): bo sung kiem tra dieu kien (c) cho ha tang tai che"
   ```
5. **Đẩy nhánh lên GitHub:**
   ```bash
   git push -u origin feature/ten-tinh-nang
   ```
6. **Tạo Pull Request (PR):**
   * Tạo PR trên GitHub hướng về nhánh **`dev`** (hoặc từ `dev` sang `main` khi chốt phiên bản).
   * Mô tả rõ thay đổi, kết quả kiểm thử và tag thành viên liên quan để review trước khi Merge.

---

## ✍️ 3. Quy Ước Đặt Tên Commit (Commit Convention)

Áp dụng chuẩn **Conventional Commits** ngắn gọn, không dấu hoặc tiếng Anh rõ nghĩa:

* `feat`: Thêm tính năng mới (vd: `feat(ui): add per-object context selector in Streamlit`)
* `fix`: Sửa lỗi (vd: `fix(rules): handle ChemicalContaminated override for Plastic`)
* `docs`: Cập nhật tài liệu (vd: `docs: sync CONTRIBUTING.md with BFO architecture`)
* `refactor`: Tối ưu/tái cấu trúc code nhưng giữ nguyên hành vi (vd: `refactor(scripts): simplify polygon to bbox conversion`)
* `test`: Thêm hoặc cập nhật kiểm thử (vd: `test(rules): add unit cases for UncertainObservationRole`)
* `chore`: Cập nhật cấu hình, thư viện (vd: `chore: pin owlready2 version in requirements.txt`)

---

## ⚠️ 4. Quy Tắc Quản Lý Dữ Liệu & Tệp Dung Lượng Lớn

> [!CAUTION]
> **Tuyệt đối KHÔNG commit các tệp/thư mục đã được chặn trong `.gitignore` lên GitHub:**
> 1. Dữ liệu ảnh & nhãn huấn luyện: `data/`, `datasets/`, `*.zip`, `*.tar.gz`
> 2. Tài liệu tham khảo PDF nặng: `papers/`
> 3. Nhật ký chạy thử nghiệm: `runs/`, `wandb/`
> 4. Môi trường ảo & bộ nhớ đệm: `venv/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`

### Quy ước lưu trữ thực tế của dự án:
* **Dataset (7.288 ảnh / 23.298 bounding boxes):** Lấy trực tiếp từ kho dữ liệu gốc của *Dipo et al. (2025)* (`MosharofHossainDipo/yolov12_dataset`) và tiền xử lý trên Google Colab thông qua `notebooks/train_yolov12_colab.ipynb` cùng `scripts/remap_labels.py`.
* **Trọng số mô hình (`models/best.pt`):** Trọng số **YOLOv12n** sau khi huấn luyện chỉ có dung lượng **~5.3 MB**, đã được lưu trực tiếp cùng bộ biểu đồ `models/metrics/` trong repository để bất kỳ ai `git clone` đều có thể chạy ứng dụng ngay trên CPU. Không commit thêm các checkpoint trung gian (`last.pt`, `epoch*.pt` hoặc các file trọng số $> 50\text{ MB}$).

---

## 🐍 5. Tiêu Chuẩn Code & Kiểm Thử (Coding Standards & Testing)

### 5.1. Chuẩn mã nguồn Python
* Sử dụng **Python 3.10+**, tuân thủ PEP 8.
* Đặt tên biến, hàm theo `snake_case` (vd: `infer_bfo_role()`, `remap_polygon_to_bbox()`).
* Đặt tên class theo `CamelCase` (vd: `BFOReasoningEngine`, `MaterialCategory`, `PhysicalContext`).
* Sử dụng đúng 6 nhãn Thực thể Vật chất chuẩn BFO: `Plastic`, `Metal_Battery`, `Paper`, `Glass`, `Organic`, `Medical`.

### 5.2. Docstring & Đồng bộ Tri thức BFO
* Các hàm xử lý chính cần có type hints và docstring ngắn gọn:
  ```python
  def infer_material_role(material: str, context: str, has_recycling_infra: bool) -> dict:
      """
      Suy diễn vai trò BFO (Role - BFO:0000023) dựa trên thực thể vật chất và ngữ cảnh.

      Args:
          material (str): Nhãn thực thể từ YOLOv12n ('Plastic', 'Metal_Battery', 'Paper', 'Glass', 'Organic', 'Medical').
          context (str): Trạng thái vật lý bề mặt tại thời điểm phân loại.
          has_recycling_infra (bool): Trạng thái hạ tầng thu hồi tại chỗ (Điều kiện c).
      Returns:
          dict: Thông tin vai trò BFO, thùng rác đích, FOL trace và hướng dẫn sơ chế.
      """
      pass
  ```
* Khi thêm hoặc sửa lớp/thuộc tính trong cơ sở tri thức, phải cập nhật đồng bộ cả `knowledge/waste_bfo.owl` và `knowledge/waste_rules.py`.

### 5.3. Kiểm thử bắt buộc trước khi tạo PR
1. **Kiểm thử độc lập Động cơ Suy diễn BFO:**
   ```bash
   python knowledge/waste_rules.py
   ```
2. **Khởi chạy và kiểm tra luồng End-to-End trên Streamlit (`http://localhost:8501`):**
   ```bash
   streamlit run app.py
   ```
   Đảm bảo không phát sinh lỗi khi tải `models/best.pt`, kiểm tra Sensor Gate ($\text{Confidence} \ge 0.60$) và hiển thị đầy đủ 3 Tabs trên giao diện.

---

## 📋 6. Lộ Trình Đã Hoàn Thành & Kết Quả Nghiệm Thu (Definition of Done)

Toàn bộ các mốc triển khai chính của đồ án v1.0 đã được hoàn thành và nghiệm thu:

* [x] **Tuần 1 — Kiến trúc & Chuẩn hóa Dữ liệu:**
  * Hoàn thiện khung repo, đặc tả PEAS và $(T, P, E)$ trong `PROJECT_CONTEXT.md`.
  * Thu thập và tiền xử lý **7.288 ảnh** (`5.121` train / `1.082` valid / `1.085` test; **23.298 bounding boxes**) qua `scripts/remap_labels.py`, quy hoạch từ 16 nhãn gốc về 6 Thực thể Vật chất BFO và chuẩn hóa Polygon $\rightarrow$ Bounding Box.

* [x] **Tuần 2 — Huấn luyện Mô hình & Xây dựng Bản thể học:**
  * Thiết lập `notebooks/train_yolov12_colab.ipynb` và `train.py`, huấn luyện `YOLOv12n` (`2.55M` tham số, 100 epochs trên GPU Tesla T4).
  * Xây dựng tệp bản thể học `knowledge/waste_bfo.owl` (OWL 2) và động cơ suy diễn `knowledge/waste_rules.py` theo 3 điều kiện $(a, b, c)$ của *Milivinti (2025)*.

* [x] **Tuần 3 — Tích hợp Hệ thống & Tối ưu Hiệu năng:**
  * Mô hình `models/best.pt` đạt **$\text{mAP@0.5} = 86.12\%$** (vượt mục tiêu PEAS $\ge 78\%$), **$\text{F1-Score} = 84.31\%$** (vượt mục tiêu $\ge 75\%$), $\text{Precision} = 86.01\%$, $\text{Recall} = 82.68\%$.
  * Hoàn thiện giao diện Streamlit 3 Tabs (`app.py`), tích hợp `YOLOv12n` $\rightarrow$ Sensor Gate ($\ge 0.60$) $\rightarrow$ `BFOReasoningEngine` $\rightarrow$ Thẻ Phán quyết BFO & FOL Trace.

* [x] **Tuần 4 — Kiểm định Toàn diện & Hoàn thiện Tài liệu:**
  * Tỷ lệ suy diễn vai trò BFO đạt **$100\%$** theo bảng chân trị Logic vị từ; cơ chế **Zero-tolerance** khóa chặt rác nguy hại; độ trễ suy luận trên CPU cá nhân **$< 0.5\text{s}$**/ảnh.
  * Hoàn thiện `README.md`, `PROJECT_CONTEXT.md` và bộ kịch bản kiểm thử demo.

---

## 💬 7. Kênh Liên Lạc & Giải Quyết Xung Đột

* **Không tự ý force push (`git push -f`)** lên nhánh `main` hoặc `dev`. Nếu gặp xung đột khi `git pull`, hãy thông báo lên nhóm để cùng xử lý.
* Mọi đề xuất mở rộng thêm lớp vật liệu, luật suy diễn BFO mới hoặc thay đổi giao diện cần được thảo luận thống nhất trước khi chỉnh sửa `waste_bfo.owl` và `waste_rules.py`.
