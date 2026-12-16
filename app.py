"""
File: app.py
Mục đích: Giao diện Tác tử AI Nhận diện Rác thải & Tư vấn Tái chế dựa trên Bản thể học Ngữ cảnh
          (Context-Aware Waste Detection & Ontological Recycling Advisory System).
          Kết nối Tầng Nhận diện YOLOv12 (models/best.pt - Dipo et al., 2025)
          với Tầng Suy luận BFO Ontology (knowledge/waste_rules.py - Milivinti, 2025).
Môi trường chạy: Máy tính cá nhân (streamlit run app.py).
"""

from __future__ import annotations
import csv
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

from knowledge.waste_rules import (
    AdvisoryDecision,
    BFOReasoningEngine,
    BFORole,
    ContaminationState,
    InfrastructureContext,
    ObservationContext,
)


# =====================================================================
# 1. CẤU HÌNH TRANG & ĐƯỜNG DẪN HỆ THỐNG (SYSTEM PATHS & CONFIG)
# =====================================================================

st.set_page_config(
    page_title="HUST AI Agent | YOLOv12 & BFO Waste Advisory",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"
METRICS_DIR = PROJECT_ROOT / "models" / "metrics"
OWL_FILE_PATH = PROJECT_ROOT / "knowledge" / "waste_bfo.owl"

# Bảng màu BGR (dùng cho OpenCV vẽ Bounding Box theo đúng màu Thùng rác đích)
ROLE_BGR_COLORS: Dict[BFORole, Tuple[int, int, int]] = {
    BFORole.IN_USE_ARTIFACT: (246, 92, 139),       # Tím (#8B5CF6)
    BFORole.RECYCLABLE_RESOURCE: (11, 158, 245),   # Vàng cam (#F59E0B)
    BFORole.ORGANIC_COMPOST: (129, 185, 16),       # Xanh lá (#10B981)
    BFORole.RESIDUAL_WASTE: (128, 114, 107),       # Xám (#6B7280)
    BFORole.HAZARDOUS_WASTE: (68, 68, 239),        # Đỏ cảnh báo (#EF4444)
    BFORole.UNCERTAIN_ENTITY: (246, 130, 59),      # Xanh dương (#3B82F6)
}


# =====================================================================
# 2. KHỞI TẠO SINGLETON CHO MODEL YOLOv12 & BFO ENGINE (CACHE RESOURCE)
# =====================================================================

@st.cache_resource(show_spinner="Đang nạp trọng số YOLOv12 (models/best.pt) và BFO Engine vào RAM...")
def load_agent_core() -> Tuple[YOLO, BFOReasoningEngine, str]:
    """
    Hàm Singleton nạp mô hình YOLOv12 và BFO Reasoning Engine đúng 1 lần duy nhất.
    Đảm bảo thời gian phản hồi suy luận < 0.5s trên CPU laptop cá nhân theo chuẩn PEAS.
    """
    if MODEL_WEIGHTS_PATH.exists():
        yolo_model = YOLO(str(MODEL_WEIGHTS_PATH))
        model_status = f"Đã nạp trọng số chuẩn: models/best.pt ({MODEL_WEIGHTS_PATH.stat().st_size / (1024*1024):.2f} MB)"
    else:
        yolo_model = YOLO("yolo12n.pt")
        model_status = "CẢNH BÁO: Chưa tìm thấy models/best.pt, đang dùng tạm yolo12n.pt gốc!"

    bfo_engine = BFOReasoningEngine(owl_path=OWL_FILE_PATH)
    return yolo_model, bfo_engine, model_status


# =====================================================================
# 3. CÁC HÀM XỬ LÝ ẢNH, VẼ BOUNDING BOX VÀ ĐỌC METRICS
# =====================================================================

def run_yolo_perception(
    image_pil: Image.Image,
    model: YOLO,
    iou_threshold: float = 0.45,
    min_det_conf: float = 0.25,
) -> Tuple[np.ndarray, List[Tuple[str, float, List[int]]], float]:
    """Chạy tầng cảm nhận thị giác YOLOv12n trả về ảnh BGR và danh sách (label, conf, xyxy)."""
    img_rgb = np.array(image_pil.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    t_start = time.perf_counter()
    results = model.predict(
        source=img_bgr,
        imgsz=640,
        conf=min_det_conf,
        iou=iou_threshold,
        verbose=False,
    )
    t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    raw_detections: List[Tuple[str, float, List[int]]] = []
    if results and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        names_map = results[0].names
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            raw_label = names_map.get(cls_id, "Plastic")
            raw_detections.append((raw_label, conf, xyxy))

    return img_bgr, raw_detections, t_elapsed_ms


def evaluate_and_annotate(
    img_bgr: np.ndarray,
    raw_detections: List[Tuple[str, float, List[int]]],
    engine: BFOReasoningEngine,
    per_object_contexts: List[ObservationContext],
) -> Tuple[np.ndarray, List[Tuple[AdvisoryDecision, List[int]]]]:
    """Suy diễn BFO cho từng thực thể theo ngữ cảnh riêng và vẽ Bounding Box đổi màu theo Role."""
    annotated_bgr = img_bgr.copy()
    decisions_with_boxes: List[Tuple[AdvisoryDecision, List[int]]] = []

    for idx, ((raw_label, conf, xyxy), ctx) in enumerate(zip(raw_detections, per_object_contexts)):
        decision = engine.evaluate(
            detected_label=raw_label,
            confidence=conf,
            context=ctx,
        )
        decisions_with_boxes.append((decision, xyxy))

        x1, y1, x2, y2 = xyxy
        box_color = ROLE_BGR_COLORS.get(decision.assigned_role, (0, 200, 255))
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), box_color, 3)

        tag_text = f"[{idx + 1}] {decision.material_category} ({conf:.0%})"
        (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        y_text_bg = max(y1 - th - 10, 0)
        cv2.rectangle(annotated_bgr, (x1, y_text_bg), (x1 + tw + 10, y_text_bg + th + 10), box_color, -1)
        cv2.putText(
            annotated_bgr,
            tag_text,
            (x1 + 5, y_text_bg + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, decisions_with_boxes


def load_final_epoch_metrics(csv_path: Path) -> Optional[Dict[str, float]]:
    """Đọc dòng cuối cùng (hoặc epoch có mAP50 cao nhất) từ models/metrics/results.csv."""
    if not csv_path.exists():
        return None
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            if not reader:
                return None
            # Tìm dòng có metrics/mAP50(B) cao nhất (tương ứng với trọng số best.pt)
            best_row = max(
                reader,
                key=lambda r: float(r.get("metrics/mAP50(B)", r.get("       metrics/mAP50(B)", 0.0)) or 0.0)
            )
            clean_row = {k.strip(): float(v.strip()) for k, v in best_row.items() if v.strip()}
            p = clean_row.get("metrics/precision(B)", 0.0)
            r = clean_row.get("metrics/recall(B)", 0.0)
            map50 = clean_row.get("metrics/mAP50(B)", 0.0)
            map50_95 = clean_row.get("metrics/mAP50-95(B)", 0.0)
            f1 = (2 * p * r) / (p + r + 1e-8)
            return {
                "epoch": int(clean_row.get("epoch", 100)),
                "precision": p,
                "recall": r,
                "f1": f1,
                "map50": map50,
                "map50_95": map50_95,
            }
    except Exception:
        return None


# =====================================================================
# 4. RENDER GIAO DIỆN THANH BÊN (SIDEBAR - CẢM BIẾN NGỮ CẢNH BFO)
# =====================================================================

yolo_model, bfo_engine, model_status_msg = load_agent_core()

with st.sidebar:
    st.markdown("## ⚙️ Cảm biến Ngữ cảnh BFO")
    st.caption("Thiết lập thông số môi trường *(Partially Observable Environment)* theo Milivinti (2025):")

    contamination_labels = {
        ContaminationState.CLEAN_INTACT: "✨ Sạch sẽ & Nguyên vẹn (Clean & Intact)",
        ContaminationState.RESIDUAL_LIQUID: "💧 Còn chất lỏng bên trong (Residual Liquid)",
        ContaminationState.FOOD_GREASE_SOILED: "🍔 Bám bẩn dầu mỡ / Thức ăn thừa (Food/Grease Soiled)",
        ContaminationState.CHEMICAL_CONTAMINATED: "☣️ Nhiễm hóa chất độc hại / Dịch y tế (Chemical/Bio Hazard)",
        ContaminationState.BROKEN_SHARP: "🔨 Vỡ vụn sắc nhọn / Biến dạng rò rỉ (Broken & Sharp)",
    }

    selected_contamination = st.radio(
        "1. Tình trạng vật lý mặc định:",
        options=list(contamination_labels.keys()),
        format_func=lambda x: contamination_labels[x],
        index=0,
    )

    infra_labels = {
        InfrastructureContext.FULL_RECYCLING_FACILITY: "🏭 Có hạ tầng thu hồi & tái chế tại chỗ (Full Recycling)",
        InfrastructureContext.BASIC_MUNICIPAL_ONLY: "🗑️ Chỉ có thu gom rác sinh hoạt cơ bản (Basic Municipal)",
    }

    selected_infra = st.radio(
        "2. Điều kiện hạ tầng kỹ thuật - kinh tế (Điều kiện c):",
        options=list(infra_labels.keys()),
        format_func=lambda x: infra_labels[x],
        index=0,
    )

    st.divider()
    st.markdown("### 🎯 Tham số Tiên đề BFO (Section 4.2)")
    cond_a_unfulfilled = st.checkbox(
        "Điều kiện (a): Vật thể đã hết công năng thiết kế ban đầu",
        value=True,
        help="Bỏ chọn để mô phỏng vật thể vẫn còn thực hiện được công năng thiết kế (chưa phải rác).",
    )
    cond_b_disposal = st.checkbox(
        "Điều kiện (b): Người sở hữu có ý định thải bỏ tại trạm",
        value=True,
        help="Bỏ chọn để mô phỏng chưa có ý định thải bỏ.",
    )

    st.divider()
    st.markdown("### 🔍 Tinh chỉnh Cảm biến Thị giác")
    min_conf_slider = st.slider(
        "Ngưỡng phát hiện YOLO tối thiểu (Detection Floor):",
        min_value=0.15,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Các vật thể có độ tin cậy >= ngưỡng này nhưng < 0.60 sẽ được bắt lại để kích hoạt cảnh báo yêu cầu chụp lại theo chuẩn PEAS.",
    )
    iou_slider = st.slider(
        "Ngưỡng chống chồng lấp NMS (IoU Threshold):",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
    )

    st.divider()
    st.success(model_status_msg)
    if bfo_engine.owl_loaded:
        st.info(
            f"OWL TBox: Đã nạp `waste_bfo.owl` "
            f"({bfo_engine.owl_stats['classes']} classes, "
            f"{bfo_engine.owl_stats['object_properties']} obj props, "
            f"{bfo_engine.owl_stats['data_properties']} data props)"
        )
    else:
        st.warning("Chưa nạp được tệp knowledge/waste_bfo.owl!")

current_context = ObservationContext(
    contamination=selected_contamination,
    infrastructure=selected_infra,
    designed_function_fulfilled=not cond_a_unfulfilled,
    disposal_intention=cond_b_disposal,
)


# =====================================================================
# 5. TIÊU ĐỀ CHÍNH & HỆ THỐNG 3 TABS
# =====================================================================

st.title("♻️ Tác tử AI Nhận diện Rác thải & Tư vấn Tái chế dựa trên Bản thể học Ngữ cảnh")
st.markdown(
    "**Học phần:** Nhập môn Trí tuệ Nhân tạo (HUST) | "
    "**Perception:** `YOLOv12n` *(Dipo et al., 2025)* | "
    "**Reasoning:** `Basic Formal Ontology - BFO` *(Milivinti, 2025)*"
)

tab_agent, tab_metrics, tab_ontology = st.tabs([
    "🚀 Trạm Phân loại & Tư vấn BFO (Live Agent)",
    "📊 Kiểm định Thực nghiệm YOLOv12 (Metrics & Benchmark)",
    "🧠 Cơ sở Tri thức Bản thể học (BFO Knowledge Base)",
])


# ---------------------------------------------------------------------
# TAB 1: TRẠM PHÂN LOẠI & SUY LUẬN BẢN THỂ HỌC BFO THỜI GIAN THỰC
# ---------------------------------------------------------------------
with tab_agent:
    input_mode = st.radio(
        "Chọn nguồn tín hiệu Cảm biến hình ảnh (Sensors):",
        options=["📁 Tải ảnh kỹ thuật số (.jpg, .png)", "📷 Chụp trực tiếp từ Webcam trạm thu gom"],
        horizontal=True,
    )

    input_image_pil: Optional[Image.Image] = None

    if input_mode.startswith("📁"):
        uploaded_file = st.file_uploader(
            "Tải lên ảnh chứa một hoặc nhiều vật thể rác (Nhựa, Pin, Giấy, Thủy tinh, Hữu cơ, Y tế):",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            input_image_pil = Image.open(uploaded_file)
    else:
        camera_photo = st.camera_input("Đặt vật thể rác trước camera và nhấn chụp:")
        if camera_photo is not None:
            input_image_pil = Image.open(camera_photo)

    if input_image_pil is not None:
        img_rgb_for_hash = np.array(input_image_pil.convert("RGB"))
        img_hash = hashlib.md5(img_rgb_for_hash.tobytes()).hexdigest()
        yolo_cache_key = (img_hash, img_rgb_for_hash.shape, iou_slider, min_conf_slider)

        # Nếu đổi ảnh mới, xóa override ngữ cảnh của các vật thể cũ
        if st.session_state.get("_last_img_hash") != img_hash:
            st.session_state["_last_img_hash"] = img_hash
            for k in [k for k in st.session_state.keys() if k.startswith("obj_state_")]:
                del st.session_state[k]

        # Nếu người dùng vừa đổi "Tình trạng vật lý mặc định" ở Sidebar, đồng bộ lại cho các vật thể
        if st.session_state.get("_prev_sidebar_contam") != current_context.contamination:
            st.session_state["_prev_sidebar_contam"] = current_context.contamination
            for k in [k for k in st.session_state.keys() if k.startswith("obj_state_")]:
                del st.session_state[k]

        if st.session_state.get("_yolo_cache_key") == yolo_cache_key:
            img_bgr, raw_detections, latency_ms = st.session_state["_yolo_cache_val"]
        else:
            img_bgr, raw_detections, latency_ms = run_yolo_perception(
                image_pil=input_image_pil,
                model=yolo_model,
                iou_threshold=iou_slider,
                min_det_conf=min_conf_slider,
            )
            st.session_state["_yolo_cache_key"] = yolo_cache_key
            st.session_state["_yolo_cache_val"] = (img_bgr, raw_detections, latency_ms)

        # Xây dựng ngữ cảnh cho từng vật thể (kế thừa mặc định từ Sidebar hoặc ghi đè riêng)
        per_object_contexts: List[ObservationContext] = []
        for idx in range(1, len(raw_detections) + 1):
            override_state = st.session_state.get(f"obj_state_{idx}", None)
            chosen_contam = override_state if override_state is not None else current_context.contamination
            per_object_contexts.append(
                ObservationContext(
                    contamination=chosen_contam,
                    infrastructure=current_context.infrastructure,
                    designed_function_fulfilled=current_context.designed_function_fulfilled,
                    disposal_intention=current_context.disposal_intention,
                )
            )

        annotated_img, detections = evaluate_and_annotate(
            img_bgr=img_bgr,
            raw_detections=raw_detections,
            engine=bfo_engine,
            per_object_contexts=per_object_contexts,
        )

        # Hàng chỉ số tổng quan PEAS
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Số thực thể phát hiện", f"{len(detections)} vật thể")
        kpi2.metric(
            "Thời gian phản hồi (Latency)",
            f"{latency_ms:.1f} ms",
            delta="Đạt chuẩn PEAS (< 500 ms)" if latency_ms < 500 else "Trên 500 ms",
        )
        hazard_count = sum(1 for d, _ in detections if d.is_hazardous_alert)
        kpi3.metric("Cảnh báo Nguy hại (Zero-tolerance)", f"{hazard_count} mục")
        retake_count = sum(1 for d, _ in detections if d.requires_retake)
        kpi4.metric("Cảnh báo Độ tin cậy thấp (<60%)", f"{retake_count} mục")

        st.divider()

        col_vis, col_reason = st.columns([1.05, 1.25], gap="large")

        with col_vis:
            st.subheader("👁️ Tầng Cảm nhận Thị giác (YOLOv12 Output)")
            st.image(
                annotated_img,
                caption=f"Ảnh đã chuẩn hóa và khoanh vùng thực thể vật chất (Thời gian suy luận: {latency_ms:.1f} ms)",
                use_container_width=True,
            )
            st.caption(
                "💡 **Thử nghiệm tính năng động của BFO:** Giữ nguyên ảnh và thay đổi **Tình trạng vật lý** "
                "ở Sidebar hoặc trực tiếp trên từng vật thể bên phải — màu Bounding Box và Vai trò BFO sẽ tự động chuyển hóa!"
            )

        with col_reason:
            st.subheader("🧠 Thẻ Phán quyết Bản thể học (BFO Reasoning Cards)")

            if not detections:
                st.warning(
                    "Không phát hiện được vật thể nào vượt qua ngưỡng lọc hiện tại. "
                    "Hãy thử giảm nhẹ thanh trượt 'Ngưỡng phát hiện YOLO tối thiểu' ở cột bên trái hoặc chụp ảnh rõ nét hơn."
                )
            else:
                for idx, (dec, bbox_coords) in enumerate(detections, start=1):
                    if dec.is_hazardous_alert:
                        st.error(
                            f"🚨 **CẢNH BÁO AN TOÀN CẤP ĐỘ CAO (Vật thể #{idx} - {dec.material_category}):** "
                            f"Phát hiện đặc tính nguy hại độc성/sinh học hoặc vật sắc nhọn! Tuyệt đối cô lập khỏi luồng rác thông thường."
                        )
                    elif dec.requires_retake:
                        st.warning(
                            f"⚠️ **YÊU CẦU CHỤP LẠI (Vật thể #{idx}):** Độ tin cậy cảm biến chỉ đạt **{dec.confidence:.1%}** "
                            f"(dưới ngưỡng an toàn PEAS 60%). Chưa đưa ra khuyến nghị vứt rác tự động."
                        )

                    st.markdown(
                        f"""
                        <div style="border-left: 8px solid {dec.target_bin_color_hex}; background-color: rgba(128,128,128,0.08);
                                    padding: 14px 18px; border-radius: 8px; margin-bottom: 8px;">
                            <h4 style="margin: 0; color: {dec.target_bin_color_hex};">
                                Vật thể #{idx}: {dec.target_bin_badge} — {dec.target_bin_name}
                            </h4>
                            <p style="margin: 6px 0 0 0; font-size: 0.95rem;">
                                <b>Thực thể (YOLOv12):</b> <code>{dec.material_category}</code> ({dec.vietnamese_material_name})
                                &nbsp;|&nbsp; <b>Confidence:</b> <code>{dec.confidence:.1%}</code>
                                &nbsp;|&nbsp; <b>Box:</b> <code>{bbox_coords}</code>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Bộ chọn ngữ cảnh riêng cho từng vật thể
                    state_options = list(contamination_labels.keys())
                    current_state = per_object_contexts[idx - 1].contamination
                    st.selectbox(
                        f"Ngữ cảnh vật lý riêng cho Vật thể #{idx}:",
                        options=state_options,
                        index=state_options.index(current_state),
                        format_func=lambda x: contamination_labels[x],
                        key=f"obj_state_{idx}",
                    )

                    with st.expander(f"🔎 Giải phẫu Suy diễn BFO & Hướng dẫn Sơ chế (Vật thể #{idx})", expanded=True):
                        entity_short = (
                            f"waste-bfo:{dec.bfo_entity_iri.split('#')[-1]}"
                            if "#" in dec.bfo_entity_iri
                            else dec.bfo_entity_iri.rsplit("/", 1)[-1]
                        )
                        st.markdown(f"- **Định danh Thực thể (`BFO:0000040`):** `{entity_short}`")
                        st.markdown(f"- **Công năng thiết kế (`BFO:0000034`):** {dec.designed_function}")
                        st.markdown(
                            "- **Đặc tính cố hữu (`BFO:0000016`):** "
                            + ", ".join(f"`{d}`" for d in dec.inherent_dispositions)
                        )
                        st.markdown(f"- **Vai trò Ngữ cảnh (`BFO:0000023`):** **`{dec.assigned_role.value}`**")
                        st.markdown(f"- **Quy trình Hiện thực hóa (`BFO:0000015`):** `{dec.target_process}`")
                        st.markdown(f"- **Mã phân loại EWC:** `{dec.ewc_code}`")

                        st.markdown("**Biểu thức Suy diễn Logic Vị từ (FOL Trace):**")
                        st.code(dec.fol_inference_trace, language="prolog")

                        if dec.rdf_triples:
                            st.markdown("**Bộ ba Tri thức OWL ABox (`RDF Triples`):**")
                            st.code("\n".join(dec.rdf_triples), language="turtle")

                        st.markdown("**Kiểm tra 3 Điều kiện Định nghĩa Rác (Milivinti, 2025 - Section 4.2):**")
                        for k_cond, v_cond in dec.bfo_conditions_check.items():
                            st.markdown(f"  - *{k_cond}:* **{v_cond}**")

                        st.markdown("**🛠️ Quy trình Sơ chế tại nguồn (Actuator Advisory):**")
                        for step_i, step_text in enumerate(dec.preprocessing_steps, start=1):
                            st.markdown(f"  {step_i}. {step_text}")
    else:
        st.info("👆 Hãy tải lên một bức ảnh rác thải hoặc bật Webcam ở phía trên để bắt đầu phiên làm việc của Tác tử.")


# ---------------------------------------------------------------------
# TAB 2: KIỂM ĐỊNH THỰC NGHIỆM YOLOv12 (ĐỌC TỪ models/metrics/)
# ---------------------------------------------------------------------
with tab_metrics:
    st.subheader("📊 Kết quả Huấn luyện & Kiểm định Thực nghiệm trên GPU Tesla T4 (100 Epochs)")
    st.markdown(
        "Dữ liệu dưới đây được trích xuất trực tiếp từ thư mục `models/metrics/` sau khi chuẩn hóa bộ dữ liệu "
        "từ 16 lớp phân mảnh về **6 lớp Thực thể Vật chất BFO** và huấn luyện mô hình `YOLOv12n`."
    )

    csv_metrics = load_final_epoch_metrics(METRICS_DIR / "results.csv")
    if csv_metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Best Epoch", f"{csv_metrics['epoch']}/100")
        m2.metric("Mean Precision (P)", f"{csv_metrics['precision']:.4f}", delta=f"{csv_metrics['precision'] - 0.73:+.4f} vs Paper")
        m3.metric("Mean Recall (R)", f"{csv_metrics['recall']:.4f}", delta=f"{csv_metrics['recall'] - 0.77:+.4f} vs Paper")
        m4.metric("F1-Score", f"{csv_metrics['f1']:.4f}", delta=f"{csv_metrics['f1'] - 0.75:+.4f} vs Mục tiêu PEAS (0.75)")
        m5.metric("mAP@0.5", f"{csv_metrics['map50']:.4f}", delta=f"{csv_metrics['map50'] - 0.78:+.4f} vs Mục tiêu PEAS (0.78)")

    st.divider()

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("#### 1. Đồ thị Hội tụ Hàm mất mát & Độ chính xác (`results.png`)")
        results_png = METRICS_DIR / "results.png"
        if results_png.exists():
            st.image(str(results_png), caption="Biểu đồ box_loss, cls_loss, dfl_loss và mAP qua 100 epochs", use_container_width=True)
        else:
            st.warning("Chưa tìm thấy file models/metrics/results.png")

    with col_chart2:
        st.markdown("#### 2. Ma trận Nhầm lẫn Chuẩn hóa 6 Lớp BFO (`confusion_matrix_normalized.png`)")
        cm_norm_png = METRICS_DIR / "confusion_matrix_normalized.png"
        if cm_norm_png.exists():
            st.image(str(cm_norm_png), caption="Ma trận nhầm lẫn chuẩn hóa trên 6 Thực thể Vật chất", use_container_width=True)
        else:
            st.warning("Chưa tìm thấy file models/metrics/confusion_matrix_normalized.png")

    col_chart3, col_chart4 = st.columns(2)
    with col_chart3:
        st.markdown("#### 3. Ma trận Nhầm lẫn Số lượng Tuyệt đối (`confusion_matrix.png`)")
        cm_png = METRICS_DIR / "confusion_matrix.png"
        if cm_png.exists():
            st.image(str(cm_png), use_container_width=True)

    with col_chart4:
        st.markdown("#### 4. Phân bố Tập dữ liệu sau khi Gộp nhãn (`labels.jpg`)")
        labels_jpg = METRICS_DIR / "labels.jpg"
        if labels_jpg.exists():
            st.image(str(labels_jpg), use_container_width=True)


# ---------------------------------------------------------------------
# TAB 3: CƠ SỞ TRI THỨC BẢN THỂ HỌC BFO (ONTOLOGY INSPECTOR)
# ---------------------------------------------------------------------
with tab_ontology:
    st.subheader("🧠 Cấu trúc Bản thể học BFO (Milivinti, 2025 - FOIS Proceedings)")
    st.markdown(
        "Dữ liệu bảng dưới đây được trích xuất **trực tiếp từ tệp `knowledge/waste_bfo.owl`** qua `owlready2`, "
        "tách biệt rõ **Thực thể Vật chất (`BFO:0000040`)**, **Công năng thiết kế (`BFO:0000034`)**, "
        "**Đặc tính cố hữu (`BFO:0000016`)**, **Vai trò ngữ cảnh (`BFO:0000023`)** và **Quy trình (`BFO:0000015`)**."
    )

    ontology_table_rows = bfo_engine.get_ontology_overview_rows()
    st.table(ontology_table_rows)

    if OWL_FILE_PATH.exists():
        with st.expander("📄 Xem mã nguồn Tệp Bản thể học chuẩn OWL 2 RDF/XML (`knowledge/waste_bfo.owl`)"):
            owl_content = OWL_FILE_PATH.read_text(encoding="utf-8")
            st.code(owl_content, language="xml")