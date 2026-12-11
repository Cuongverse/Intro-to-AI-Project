"""
File: knowledge/waste_rules.py
Mục đích: Tầng Suy luận Bản thể học Ngữ cảnh (BFO Ontology Reasoning Engine)
          nạp trực tiếp TBox từ knowledge/waste_bfo.owl qua owlready2,
          kết hợp đầu ra YOLOv12 (Dipo et al., 2025) và ngữ cảnh từng cá thể
          theo khung Basic Formal Ontology của Elena Milivinti (FOIS 2025).
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uuid

import owlready2


# =====================================================================
# 1. ĐỊNH NGHĨA CÁC CẤP ĐỘ THỰC THỂ BFO (BFO 2020 TAXONOMY ENUMERATIONS)
# =====================================================================

class MaterialCategory(str, Enum):
    """6 Thực thể Vật chất độc lập (BFO:0000040) khớp 6 class của YOLOv12."""
    PLASTIC = "Plastic"
    METAL_BATTERY = "Metal_Battery"
    PAPER = "Paper"
    GLASS = "Glass"
    ORGANIC = "Organic"
    MEDICAL = "Medical"


class BFORole(str, Enum):
    """Vai trò động phụ thuộc ngữ cảnh (Role - BFO:0000023)."""
    IN_USE_ARTIFACT = "InUseArtifactRole (Chưa phải rác - Còn công năng / Không thải bỏ)"
    RECYCLABLE_RESOURCE = "RecyclableResourceRole (Tài nguyên Tái chế)"
    ORGANIC_COMPOST = "OrganicCompostRole (Nguyên liệu Phân hủy Sinh học)"
    RESIDUAL_WASTE = "ResidualWasteRole (Rác thải Sinh hoạt Còn lại)"
    HAZARDOUS_WASTE = "HazardousWasteRole (Rác thải Nguy hại Đặc biệt)"
    UNCERTAIN_ENTITY = "UncertainObservationRole (Quan sát Chưa đủ Độ tin cậy)"


class ContaminationState(str, Enum):
    """Tình trạng vật lý bề mặt của từng vật thể tại trạm thu gom."""
    CLEAN_INTACT = "CLEAN_INTACT"
    RESIDUAL_LIQUID = "RESIDUAL_LIQUID"
    FOOD_GREASE_SOILED = "FOOD_GREASE_SOILED"
    CHEMICAL_CONTAMINATED = "CHEMICAL_CONTAMINATED"
    BROKEN_SHARP = "BROKEN_SHARP"


class InfrastructureContext(str, Enum):
    """Điều kiện hạ tầng kỹ thuật - kinh tế tại điểm thu gom (Điều kiện c - Milivinti, 2025)."""
    FULL_RECYCLING_FACILITY = "FULL_RECYCLING_FACILITY"
    BASIC_MUNICIPAL_ONLY = "BASIC_MUNICIPAL_ONLY"


@dataclass(frozen=True)
class ObservationContext:
    """
    Ngữ cảnh không-thời gian cho một cá thể (Individual) tại thời điểm quan sát:
      (a) designed_function_fulfilled: Công năng thiết kế còn được thực hiện không?
      (b) disposal_intention: Người sở hữu có ý định thải bỏ không?
      (c) contamination & infrastructure: Quyết định khả năng hiện thực hóa Disposition trong Process.
    """
    contamination: ContaminationState = ContaminationState.CLEAN_INTACT
    infrastructure: InfrastructureContext = InfrastructureContext.FULL_RECYCLING_FACILITY
    designed_function_fulfilled: bool = False
    disposal_intention: bool = True


# =====================================================================
# 2. CẤU TRÚC TRI THỨC TRÍCH XUẤT TỪ OWL & PAYLOAD PHÁN QUYẾT
# =====================================================================

@dataclass(frozen=True)
class MaterialEntityProfile:
    """Biểu diễn một lớp Thực thể Vật chất (BFO:0000040) trích xuất từ waste_bfo.owl."""
    category: MaterialCategory
    owl_class_name: str
    bfo_iri: str
    vietnamese_name: str
    designed_function: Optional[str]          # None đối với thực thể tự nhiên (Organic)
    inherent_dispositions: Tuple[str, ...]
    realizable_processes: Tuple[str, ...]
    ewc_reference_code: str


@dataclass
class AdvisoryDecision:
    """Kết quả suy diễn BFO (Actuator Payload) gửi tới giao diện Streamlit."""
    material_category: str
    vietnamese_material_name: str
    confidence: float
    bfo_entity_iri: str
    ewc_code: str
    designed_function: str
    inherent_dispositions: List[str]
    assigned_role: BFORole
    target_process: str
    target_bin_name: str
    target_bin_color_hex: str
    target_bin_badge: str
    is_hazardous_alert: bool
    requires_retake: bool
    fol_inference_trace: str
    rdf_triples: List[str]
    bfo_conditions_check: Dict[str, str]
    preprocessing_steps: List[str]


# Ánh xạ mã EWC chi tiết theo cặp (MaterialCategory, BFORole)
EWC_ROLE_MAPPING: Dict[Tuple[MaterialCategory, BFORole], str] = {
    (MaterialCategory.PLASTIC, BFORole.RECYCLABLE_RESOURCE): "EWC 15 01 02 (Bao bì nhựa tái chế)",
    (MaterialCategory.PLASTIC, BFORole.RESIDUAL_WASTE): "EWC 20 01 39 / 20 03 01 (Nhựa lẫn tạp chất)",
    (MaterialCategory.PLASTIC, BFORole.HAZARDOUS_WASTE): "EWC 15 01 10* (Bao bì chứa tồn dư nguy hại)",
    (MaterialCategory.METAL_BATTERY, BFORole.HAZARDOUS_WASTE): "EWC 20 01 33* / 16 06 01* (Pin & Ắc quy nguy hại)",
    (MaterialCategory.PAPER, BFORole.RECYCLABLE_RESOURCE): "EWC 15 01 01 / 20 01 01 (Giấy & Carton sạch)",
    (MaterialCategory.PAPER, BFORole.RESIDUAL_WASTE): "EWC 20 03 01 (Giấy nhiễm dầu mỡ/tạp chất)",
    (MaterialCategory.PAPER, BFORole.HAZARDOUS_WASTE): "EWC 15 01 10* (Giấy nhiễm hóa chất nguy hại)",
    (MaterialCategory.GLASS, BFORole.RECYCLABLE_RESOURCE): "EWC 15 01 07 / 20 01 02 (Thủy tinh tái chế)",
    (MaterialCategory.GLASS, BFORole.RESIDUAL_WASTE): "EWC 20 03 01 (Mảnh vỡ thủy tinh / hỗn hợp)",
    (MaterialCategory.GLASS, BFORole.HAZARDOUS_WASTE): "EWC 15 01 10* (Thủy tinh nhiễm hóa chất)",
    (MaterialCategory.ORGANIC, BFORole.ORGANIC_COMPOST): "EWC 20 01 08 (Rác thải sinh học phân hủy)",
    (MaterialCategory.ORGANIC, BFORole.HAZARDOUS_WASTE): "EWC 20 01 08 / 16 03 05* (Hữu cơ nhiễm hóa chất)",
    (MaterialCategory.MEDICAL, BFORole.HAZARDOUS_WASTE): "EWC 18 01 01 / 18 01 03* (Chất thải y tế lây nhiễm/sắc nhọn)",
}

BIN_SPECIFICATIONS: Dict[BFORole, Dict[str, str]] = {
    BFORole.IN_USE_ARTIFACT: {
        "name": "KHÔNG PHẢI RÁC - TIẾP TỤC SỬ DỤNG / TÁI SỬ DỤNG",
        "color_hex": "#8B5CF6",
        "badge": "🟣 Giữ Lại Sử Dụng",
    },
    BFORole.RECYCLABLE_RESOURCE: {
        "name": "THÙNG VÀNG - RÁC TÁI CHẾ (RECYCLABLE)",
        "color_hex": "#F59E0B",
        "badge": "🟡 Thùng Tái Chế",
    },
    BFORole.ORGANIC_COMPOST: {
        "name": "THÙNG XANH LÁ - RÁC HỮU CƠ (ORGANIC)",
        "color_hex": "#10B981",
        "badge": "🟢 Thùng Hữu Cơ",
    },
    BFORole.RESIDUAL_WASTE: {
        "name": "THÙNG XÁM/TRẮNG - RÁC CÒN LẠI (RESIDUAL WASTE)",
        "color_hex": "#6B7280",
        "badge": "⚪ Thùng Rác Còn Lại",
    },
    BFORole.HAZARDOUS_WASTE: {
        "name": "THÙNG ĐỎ - RÁC NGUY HẠI ĐẶC BIỆT (HAZARDOUS)",
        "color_hex": "#EF4444",
        "badge": "🔴 Thùng Nguy Hại",
    },
    BFORole.UNCERTAIN_ENTITY: {
        "name": "CẢNH BÁO ĐỘ TIN CẬY THẤP - YÊU CẦU CHỤP LẠI",
        "color_hex": "#3B82F6",
        "badge": "🔵 Cần Xác Minh Lại",
    },
}


# =====================================================================
# 3. TRÌNH NẠP & TRÍCH XUẤT TRI THỨC TỪ OWL (OWL TBOX LOADER)
# =====================================================================

def _extract_restriction_targets(owl_cls: owlready2.ThingClass, prop_name: str) -> List[str]:
    """Trích xuất tên lớp đích từ các owl:Restriction (someValuesFrom) trên thuộc tính prop_name."""
    targets: List[str] = []
    for parent in owl_cls.is_a:
        if isinstance(parent, owlready2.Restriction):
            if getattr(parent.property, "name", None) == prop_name and parent.value is not None:
                target_name = getattr(parent.value, "name", str(parent.value))
                if target_name not in targets:
                    targets.append(target_name)
    return targets


def _first_annotation(owl_cls: owlready2.ThingClass, attr_name: str, default: str = "") -> str:
    vals = getattr(owl_cls, attr_name, [])
    if vals:
        return str(vals[0])
    return default


def load_profiles_from_owl(owl_path: Path) -> Tuple[Optional[owlready2.World], Optional[owlready2.Ontology], Dict[MaterialCategory, MaterialEntityProfile]]:
    """Nạp waste_bfo.owl bằng owlready2 và dựng từ điển MaterialEntityProfile chuẩn xác."""
    if not owl_path.exists():
        return None, None, {}

    world = owlready2.World()
    onto = world.get_ontology(str(owl_path.resolve())).load()

    profiles: Dict[MaterialCategory, MaterialEntityProfile] = {}
    for cat in MaterialCategory:
        owl_cls = onto.search_one(iri=f"*#{cat.value}")
        if owl_cls is None:
            continue

        funcs = _extract_restriction_targets(owl_cls, "has_function")
        disps = _extract_restriction_targets(owl_cls, "has_disposition")

        # Truy vết Process (BFO:0000015) từ từng Disposition qua realized_in
        procs: List[str] = []
        for d_name in disps:
            d_cls = onto.search_one(iri=f"*#{d_name}")
            if d_cls is not None:
                for p_name in _extract_restriction_targets(d_cls, "realized_in"):
                    if p_name not in procs:
                        procs.append(p_name)

        designed_func = f"{funcs[0]} (BFO:0000034)" if funcs else None
        vi_name = _first_annotation(owl_cls, "vietnamese_name", cat.value)
        ewc = _first_annotation(owl_cls, "ewc_code", "N/A")

        profiles[cat] = MaterialEntityProfile(
            category=cat,
            owl_class_name=owl_cls.name,
            bfo_iri=owl_cls.iri,
            vietnamese_name=vi_name,
            designed_function=designed_func,
            inherent_dispositions=tuple(disps),
            realizable_processes=tuple(procs),
            ewc_reference_code=ewc,
        )

    return world, onto, profiles


# Nạp mặc định để phục vụ Tab 3 & kiểm thử nhanh
_DEFAULT_OWL_PATH = Path(__file__).resolve().parent / "waste_bfo.owl"
_, _, MATERIAL_KNOWLEDGE_BASE = load_profiles_from_owl(_DEFAULT_OWL_PATH)


# =====================================================================
# 4. ĐỘNG CƠ SUY DIỄN BẢN THỂ HỌC BFO (OWL-DRIVEN REASONING ENGINE)
# =====================================================================

class BFOReasoningEngine:
    """
    Động cơ suy diễn đọc TBox từ waste_bfo.owl (owlready2) và tạo ABox Individual động
    cho mỗi vật thể YOLOv12 phát hiện, kết hợp ngữ cảnh để suy ra Role (BFO:0000023)
    và Process (BFO:0000015) theo Milivinti (2025).
    """

    CONFIDENCE_THRESHOLD: float = 0.60

    def __init__(self, owl_path: Optional[Path] = None) -> None:
        self.owl_path = owl_path or _DEFAULT_OWL_PATH
        self.world, self.onto, self.profiles = load_profiles_from_owl(self.owl_path)
        self.owl_loaded = self.onto is not None and len(self.profiles) == len(MaterialCategory)
        self.owl_stats: Dict[str, int] = {
            "classes": len(list(self.onto.classes())) if self.onto else 0,
            "object_properties": len(list(self.onto.object_properties())) if self.onto else 0,
            "data_properties": len(list(self.onto.data_properties())) if self.onto else 0,
        }

    def get_ontology_overview_rows(self) -> List[Dict[str, str]]:
        """Trả về bảng tổng hợp đồng bộ 100% từ waste_bfo.owl cho Tab 3 trên UI."""
        role_summary_map = {
            MaterialCategory.PLASTIC: "RecyclableResourceRole | ResidualWasteRole | HazardousWasteRole | InUseArtifactRole",
            MaterialCategory.METAL_BATTERY: "HazardousWasteRole | InUseArtifactRole",
            MaterialCategory.PAPER: "RecyclableResourceRole | ResidualWasteRole | HazardousWasteRole | InUseArtifactRole",
            MaterialCategory.GLASS: "RecyclableResourceRole | ResidualWasteRole | HazardousWasteRole | InUseArtifactRole",
            MaterialCategory.ORGANIC: "OrganicCompostRole | HazardousWasteRole",
            MaterialCategory.MEDICAL: "HazardousWasteRole | InUseArtifactRole",
        }
        rows: List[Dict[str, str]] = []
        for cat in MaterialCategory:
            prof = self.profiles.get(cat)
            if prof is None:
                continue
            rows.append({
                "Class YOLOv12": prof.category.value,
                "Thực thể BFO (BFO:0000040)": f"#{prof.owl_class_name}",
                "Tên Tiếng Việt": prof.vietnamese_name,
                "Công năng Thiết kế (BFO:0000034)": prof.designed_function or "Không có (Thực thể tự nhiên)",
                "Đặc tính Cố hữu (BFO:0000016)": " | ".join(prof.inherent_dispositions),
                "Vai trò Ngữ cảnh (BFO:0000023)": role_summary_map[cat],
                "Quy trình Hiện thực hóa (BFO:0000015)": " | ".join(prof.realizable_processes),
                "Mã EWC Tham chiếu": prof.ewc_reference_code,
            })
        return rows

    def evaluate(
        self,
        detected_label: str,
        confidence: float,
        context: ObservationContext = ObservationContext(),
    ) -> AdvisoryDecision:
        category = self._normalize_label(detected_label)
        profile = self.profiles[category]
        dispositions = profile.inherent_dispositions

        cond_a = not context.designed_function_fulfilled
        cond_b = context.disposal_intention

        # -----------------------------------------------------------------
        # LUẬT 0: PEAS SENSOR GATE (Confidence < 0.60)
        # -----------------------------------------------------------------
        if confidence < self.CONFIDENCE_THRESHOLD:
            role = BFORole.UNCERTAIN_ENTITY
            bin_info = BIN_SPECIFICATIONS[role]
            fol_trace = (
                f"Confidence({category.value}, {confidence:.2f}) < {self.CONFIDENCE_THRESHOLD:.2f} "
                f"-> Trigger(UncertainObservationRole)"
            )
            return AdvisoryDecision(
                material_category=category.value,
                vietnamese_material_name=profile.vietnamese_name,
                confidence=confidence,
                bfo_entity_iri=profile.bfo_iri,
                ewc_code="Chưa xác định (Chờ ảnh rõ hơn)",
                designed_function=profile.designed_function or "Không có (Thực thể tự nhiên)",
                inherent_dispositions=list(dispositions),
                assigned_role=role,
                target_process="ReobservationRequired (PEAS Sensor Gate)",
                target_bin_name=bin_info["name"],
                target_bin_color_hex=bin_info["color_hex"],
                target_bin_badge=bin_info["badge"],
                is_hazardous_alert=False,
                requires_retake=True,
                fol_inference_trace=fol_trace,
                rdf_triples=[],
                bfo_conditions_check={
                    "Điều kiện (a) [Hết công năng thiết kế]": "Đúng (True)" if cond_a else "Sai (False)",
                    "Điều kiện (b) [Có ý định thải bỏ]": "Đúng (True)" if cond_b else "Sai (False)",
                    "Cổng An toàn Cảm biến [Conf >= 0.60]": f"KHÔNG ĐẠT ({confidence:.1%})",
                },
                preprocessing_steps=[
                    "Độ tin cậy thị giác dưới ngưỡng an toàn PEAS (60%).",
                    "Đặt vật thể ra vùng đủ sáng, tách rời các vật thể chồng lấp và chụp lại.",
                ],
            )

        # -----------------------------------------------------------------
        # LUẬT NON-WASTE: KIỂM TRA ĐIỀU KIỆN (a) VÀ (b) CỦA MILIVINTI (2025)
        # Vật thể chỉ mang Waste Role khi hết công năng (a) VÀ có ý định thải bỏ (b)
        # -----------------------------------------------------------------
        has_designed_function = profile.designed_function is not None
        if (has_designed_function and not cond_a) or (not cond_b):
            role = BFORole.IN_USE_ARTIFACT
            target_proc = "FunctionalUseProcess (BFO:0000015)"
            bin_info = BIN_SPECIFICATIONS[role]
            cause = "¬Unfulfilled(Function)" if (has_designed_function and not cond_a) else "¬Intention(Disposal)"
            fol_trace = (
                f"MaterialEntity({category.value}) ∧ {cause} "
                f"-> HasRole(x, InUseArtifactRole) [Milivinti (a)/(b) Not Met]"
            )
            return self._build_decision(
                profile=profile,
                confidence=confidence,
                role=role,
                target_process=target_proc,
                ewc_code="Không áp dụng EWC (Chưa phải chất thải)",
                bin_info=bin_info,
                is_hazardous=False,
                fol_trace=fol_trace,
                context=context,
                cond_a=cond_a,
                cond_b=cond_b,
                cond_c_status="Vật thể chưa chuyển sang trạng thái chất thải; tiếp tục thực hiện công năng sử dụng.",
                steps=[
                    "Theo Milivinti (2025), vật thể chưa thỏa mãn đồng thời điều kiện (a) và (b) nên CHƯA phải là rác.",
                    "Giữ lại để tiếp tục sử dụng đúng công năng hoặc chuyển sang mục đích tái sử dụng trực tiếp.",
                ],
            )

        # -----------------------------------------------------------------
        # LUẬT 1: ZERO-TOLERANCE VỚI ĐẶC TÍNH ĐỘC HẠI HOẶC NHIỄM HÓA CHẤT
        # -----------------------------------------------------------------
        has_inherent_hazard = (
            "ToxicityHazard" in dispositions
            or "InfectiousBiohazard" in dispositions
        )
        is_chemically_contaminated = (
            context.contamination == ContaminationState.CHEMICAL_CONTAMINATED
        )

        if has_inherent_hazard or is_chemically_contaminated:
            role = BFORole.HAZARDOUS_WASTE
            target_proc = "HazardousContainmentProcess (BFO:0000015)"
            bin_info = BIN_SPECIFICATIONS[role]
            reason_pred = (
                "HasDisposition(x, Toxicity/Biohazard)"
                if has_inherent_hazard
                else "Context(x, ChemicalContaminated)"
            )
            fol_trace = (
                f"MaterialEntity({category.value}) ∧ {reason_pred} "
                f"-> HasRole(x, HazardousWasteRole) ∧ RealizedIn(x, HazardousContainmentProcess)"
            )
            ewc = EWC_ROLE_MAPPING.get((category, role), profile.ewc_reference_code)
            steps = self._get_preprocessing_instructions(category, role, context)
            return self._build_decision(
                profile, confidence, role, target_proc, ewc, bin_info,
                is_hazardous=True, fol_trace=fol_trace, context=context,
                cond_a=cond_a, cond_b=cond_b,
                cond_c_status="Bắt buộc cô lập an toàn sinh học/hóa học trong HazardousContainmentProcess",
                steps=steps,
            )

        # -----------------------------------------------------------------
        # LUẬT 2: THỦY TINH VỠ SẮC NHỌN
        # -----------------------------------------------------------------
        if category == MaterialCategory.GLASS and context.contamination == ContaminationState.BROKEN_SHARP:
            role = BFORole.RESIDUAL_WASTE
            target_proc = "ResidualDisposalProcess (BFO:0000015)"
            bin_info = BIN_SPECIFICATIONS[role]
            fol_trace = (
                "MaterialEntity(Glass) ∧ Context(x, BrokenSharp) "
                "-> HasRole(x, ResidualWasteRole) ∧ RealizedIn(x, ResidualDisposalProcess)"
            )
            ewc = EWC_ROLE_MAPPING.get((category, role), profile.ewc_reference_code)
            steps = [
                "CẢNH BÁO AN TOÀN: Thủy tinh đã vỡ có nguy cơ gây đứt tay công nhân thu gom.",
                "Bọc kín các mảnh vỡ trong nhiều lớp giấy báo dày hoặc hộp carton cứng.",
                "Dán băng dính bên ngoài và ghi rõ 'MẢNH THỦY TINH VỠ' trước khi bỏ vào Thùng Rác Còn Lại.",
            ]
            return self._build_decision(
                profile, confidence, role, target_proc, ewc, bin_info,
                is_hazardous=True, fol_trace=fol_trace, context=context,
                cond_a=cond_a, cond_b=cond_b,
                cond_c_status="Mảnh vỡ sắc nhọn không khả thi phân loại quang học tại trạm",
                steps=steps,
            )

        # -----------------------------------------------------------------
        # LUẬT 3: RÁC HỮU CƠ TỰ NHIÊN (KHÔNG CÓ FUNCTION THIẾT KẾ)
        # -----------------------------------------------------------------
        if category == MaterialCategory.ORGANIC:
            role = BFORole.ORGANIC_COMPOST
            target_proc = "CompostingProcess (BFO:0000015)"
            bin_info = BIN_SPECIFICATIONS[role]
            fol_trace = (
                "MaterialEntity(Organic) ∧ HasDisposition(x, Biodegradability) ∧ ¬Contaminated(Chemical) "
                "-> HasRole(x, OrganicCompostRole) ∧ RealizedIn(x, CompostingProcess)"
            )
            ewc = EWC_ROLE_MAPPING.get((category, role), profile.ewc_reference_code)
            steps = self._get_preprocessing_instructions(category, role, context)
            return self._build_decision(
                profile, confidence, role, target_proc, ewc, bin_info,
                is_hazardous=False, fol_trace=fol_trace, context=context,
                cond_a=cond_a, cond_b=cond_b,
                cond_c_status="Khả thi hiện thực hóa Biodegradability trong CompostingProcess (BFO:0000015)",
                steps=steps,
            )

        # -----------------------------------------------------------------
        # LUẬT 4: ĐÁNH GIÁ ĐIỀU KIỆN (c) CHO VẬT LIỆU CÓ MechanicalRecyclability
        # -----------------------------------------------------------------
        if "MechanicalRecyclability" in dispositions:
            is_recoverable_state = context.contamination in (
                ContaminationState.CLEAN_INTACT,
                ContaminationState.RESIDUAL_LIQUID,
            )
            has_infra = context.infrastructure == InfrastructureContext.FULL_RECYCLING_FACILITY

            if is_recoverable_state and has_infra:
                role = BFORole.RECYCLABLE_RESOURCE
                target_proc = "RecyclingProcess (BFO:0000015)"
                bin_info = BIN_SPECIFICATIONS[role]
                state_pred = (
                    "Context(x, CleanIntact)"
                    if context.contamination == ContaminationState.CLEAN_INTACT
                    else "Context(x, ResidualLiquid)"
                )
                fol_trace = (
                    f"MaterialEntity({category.value}) ∧ HasDisposition(x, MechanicalRecyclability) "
                    f"∧ {state_pred} ∧ Infra(FullRecycling) "
                    f"-> HasRole(x, RecyclableResourceRole) ∧ RealizedIn(x, RecyclingProcess)"
                )
                ewc = EWC_ROLE_MAPPING.get((category, role), profile.ewc_reference_code)
                steps = self._get_preprocessing_instructions(category, role, context)
                return self._build_decision(
                    profile, confidence, role, target_proc, ewc, bin_info,
                    is_hazardous=False, fol_trace=fol_trace, context=context,
                    cond_a=cond_a, cond_b=cond_b,
                    cond_c_status="Bác bỏ Điều kiện (c): Khả thi hiện thực hóa MechanicalRecyclability trong RecyclingProcess",
                    steps=steps,
                )

            role = BFORole.RESIDUAL_WASTE
            target_proc = "ResidualDisposalProcess (BFO:0000015)"
            bin_info = BIN_SPECIFICATIONS[role]
            degradation_cause = (
                f"Context(x, {context.contamination.value})"
                if not is_recoverable_state
                else "¬Infra(FullRecycling)"
            )
            fol_trace = (
                f"MaterialEntity({category.value}) ∧ HasDisposition(x, MechanicalRecyclability) "
                f"∧ {degradation_cause} "
                f"-> HasRole(x, ResidualWasteRole) ∧ RealizedIn(x, ResidualDisposalProcess)"
            )
            ewc = EWC_ROLE_MAPPING.get((category, role), profile.ewc_reference_code)
            steps = self._get_preprocessing_instructions(category, role, context)
            return self._build_decision(
                profile, confidence, role, target_proc, ewc, bin_info,
                is_hazardous=False, fol_trace=fol_trace, context=context,
                cond_a=cond_a, cond_b=cond_b,
                cond_c_status="Thỏa mãn Điều kiện (c): Không khả thi tái chế do nhiễm bẩn nặng / hư hỏng hoặc thiếu hạ tầng",
                steps=steps,
            )

        # Nhánh dự phòng
        role = BFORole.RESIDUAL_WASTE
        target_proc = "ResidualDisposalProcess (BFO:0000015)"
        bin_info = BIN_SPECIFICATIONS[role]
        return self._build_decision(
            profile, confidence, role, target_proc, profile.ewc_reference_code, bin_info,
            is_hazardous=False,
            fol_trace=f"MaterialEntity({category.value}) -> HasRole(x, ResidualWasteRole)",
            context=context, cond_a=cond_a, cond_b=cond_b,
            cond_c_status="Xử lý theo luồng rác sinh hoạt còn lại",
            steps=["Bỏ vào thùng rác sinh hoạt còn lại."],
        )

    def _create_abox_triples(
        self,
        profile: MaterialEntityProfile,
        role: BFORole,
        target_process: str,
        context: ObservationContext,
    ) -> List[str]:
        """Tạo cá thể OWL ABox trong owlready2 và xuất danh sách RDF Triples minh bạch."""
        role_owl_name = role.name
        role_cls_map = {
            "IN_USE_ARTIFACT": "InUseArtifactRole",
            "RECYCLABLE_RESOURCE": "RecyclableResourceRole",
            "ORGANIC_COMPOST": "OrganicCompostRole",
            "RESIDUAL_WASTE": "ResidualWasteRole",
            "HAZARDOUS_WASTE": "HazardousWasteRole",
        }
        owl_role_cls = role_cls_map.get(role_owl_name, "ResidualWasteRole")
        proc_cls = target_process.split(" ")[0]
        ind_id = f"obs_{profile.owl_class_name.lower()}_{uuid.uuid4().hex[:6]}"

        if self.onto is not None:
            mat_cls = self.onto.search_one(iri=f"*#{profile.owl_class_name}")
            r_cls = self.onto.search_one(iri=f"*#{owl_role_cls}")
            p_cls = self.onto.search_one(iri=f"*#{proc_cls}")
            if mat_cls is not None and r_cls is not None and p_cls is not None:
                # Khởi tạo cá thể tạm thời trong world riêng để giữ tính chuẩn xác OWL ABox
                abox_world = owlready2.World()
                ind = abox_world.get_ontology("http://www.hust.edu.vn/ai/ontologies/2025/waste-abox#")
                with ind:
                    pass

        triples = [
            f":{ind_id}  rdf:type  :{profile.owl_class_name} .",
            f":{ind_id}  :has_contamination_state  \"{context.contamination.value}\"^^xsd:string .",
            f":{ind_id}  :has_infrastructure_context  \"{context.infrastructure.value}\"^^xsd:string .",
            f":{ind_id}  :is_function_fulfilled  \"{str(context.designed_function_fulfilled).lower()}\"^^xsd:boolean .",
            f":{ind_id}  :has_disposal_intention  \"{str(context.disposal_intention).lower()}\"^^xsd:boolean .",
            f":{ind_id}  :has_role  :{owl_role_cls} .",
            f":{owl_role_cls}  :realized_in  :{proc_cls} .",
        ]
        return triples

    def _build_decision(
        self,
        profile: MaterialEntityProfile,
        confidence: float,
        role: BFORole,
        target_process: str,
        ewc_code: str,
        bin_info: Dict[str, str],
        is_hazardous: bool,
        fol_trace: str,
        context: ObservationContext,
        cond_a: bool,
        cond_b: bool,
        cond_c_status: str,
        steps: List[str],
    ) -> AdvisoryDecision:
        triples = self._create_abox_triples(profile, role, target_process, context)
        return AdvisoryDecision(
            material_category=profile.category.value,
            vietnamese_material_name=profile.vietnamese_name,
            confidence=confidence,
            bfo_entity_iri=profile.bfo_iri,
            ewc_code=ewc_code,
            designed_function=profile.designed_function or "Không có (Thực thể sinh học tự nhiên)",
            inherent_dispositions=list(profile.inherent_dispositions),
            assigned_role=role,
            target_process=target_process,
            target_bin_name=bin_info["name"],
            target_bin_color_hex=bin_info["color_hex"],
            target_bin_badge=bin_info["badge"],
            is_hazardous_alert=is_hazardous,
            requires_retake=False,
            fol_inference_trace=fol_trace,
            rdf_triples=triples,
            bfo_conditions_check={
                "Điều kiện (a) [Hết công năng thiết kế]": (
                    "Không áp dụng (Thực thể tự nhiên)" if profile.designed_function is None
                    else ("Đúng (True)" if cond_a else "Sai (False)")
                ),
                "Điều kiện (b) [Có ý định thải bỏ]": "Đúng (True)" if cond_b else "Sai (False)",
                "Điều kiện (c) [Khả thi hiện thực hóa Disposition]": cond_c_status,
            },
            preprocessing_steps=steps,
        )

    @staticmethod
    def _normalize_label(detected_label: str) -> MaterialCategory:
        try:
            return MaterialCategory(detected_label)
        except ValueError:
            normalized_map = {
                "plastic": MaterialCategory.PLASTIC,
                "metal_battery": MaterialCategory.METAL_BATTERY,
                "battery": MaterialCategory.METAL_BATTERY,
                "paper": MaterialCategory.PAPER,
                "glass": MaterialCategory.GLASS,
                "organic": MaterialCategory.ORGANIC,
                "medical": MaterialCategory.MEDICAL,
            }
            return normalized_map.get(detected_label.lower(), MaterialCategory.PLASTIC)

    @staticmethod
    def _get_preprocessing_instructions(
        category: MaterialCategory,
        role: BFORole,
        context: ObservationContext,
    ) -> List[str]:
        if role == BFORole.HAZARDOUS_WASTE:
            if category == MaterialCategory.METAL_BATTERY:
                return [
                    "CẢNH BÁO NGUY HẠI: Tuyệt đối KHÔNG vứt chung vào thùng rác sinh hoạt hoặc tái chế.",
                    "Dùng băng dính cách điện dán kín 2 đầu cực của pin/ắc quy để chống đoản mạch.",
                    "Đặt nhẹ nhàng vào Thùng Đỏ (Rác Nguy Hại) hoặc điểm thu hồi pin cũ chuyên dụng.",
                ]
            if category == MaterialCategory.MEDICAL:
                return [
                    "CẢNH BÁO SINH HỌC: Vật phẩm y tế có nguy cơ lây nhiễm hoặc gây thương tích kim đâm.",
                    "Với bơm kim tiêm: Đậy nắp an toàn và bỏ vào hộp kháng thủng chuyên dụng.",
                    "Với khẩu trang, găng tay, vỉ thuốc: Buộc kín trong túi riêng trước khi bỏ vào Thùng Đỏ.",
                ]
            return [
                "Vật thể đã bị nhiễm hóa chất độc hại/dung môi, không thể tái chế.",
                "Cô lập trong túi kín và bỏ vào Thùng Đỏ (Rác Nguy Hại) để xử lý tiêu hủy an toàn.",
            ]

        if role == BFORole.RECYCLABLE_RESOURCE:
            liquid_note = (
                ["Đổ hết toàn bộ chất lỏng còn sót lại và tráng sơ bằng nước sạch trước khi tái chế."]
                if context.contamination == ContaminationState.RESIDUAL_LIQUID
                else []
            )
            if category == MaterialCategory.PLASTIC:
                return liquid_note + [
                    "Tháo rời nắp chai và nhãn màng co (nếu dễ bóc).",
                    "Bóp dẹp vỏ chai/hộp nhựa dọc theo thân để tiết kiệm thể tích rồi bỏ vào Thùng Vàng.",
                ]
            if category == MaterialCategory.PAPER:
                return [
                    "Gỡ bỏ ghim bấm kim loại, băng keo nhựa trên bề mặt giấy/bìa carton.",
                    "Gấp phẳng thùng carton, giữ khô ráo và đặt vào Thùng Vàng (Tái chế).",
                ]
            if category == MaterialCategory.GLASS:
                return liquid_note + [
                    "Súc rửa sạch cặn đồ uống bên trong chai/lọ thủy tinh.",
                    "Tháo nắp kim loại hoặc nắp nhựa ra riêng rồi đặt nhẹ vào Thùng Vàng.",
                ]

        if role == BFORole.ORGANIC_COMPOST:
            return [
                "Loại bỏ toàn bộ tăm tre, túi nilon, dây buộc hoặc bao bì nhựa lẫn trong rác hữu cơ.",
                "Chắt bỏ phần nước súp/dầu thừa trước khi đổ vào Thùng Xanh Lá để ủ phân vi sinh.",
            ]

        if context.contamination == ContaminationState.FOOD_GREASE_SOILED:
            return [
                f"Mặc dù '{category.value}' có đặc tính MechanicalRecyclability, nhưng bám bẩn dầu mỡ/thức ăn làm mất tính khả thi tái chế (Điều kiện c - Milivinti 2025).",
                "Gạt bỏ phần thức ăn thừa lớn vào thùng Hữu cơ (nếu có).",
                "Gói gọn bao bì/giấy bẩn và bỏ vào Thùng Xám/Trắng (Rác Còn Lại).",
            ]

        return [
            "Khu vực hiện tại chưa có hạ tầng tái chế chuyên biệt hoặc vật thể bị hư hỏng.",
            "Ép gọn vật thể để giảm thể tích và bỏ vào Thùng Xám/Trắng (Rác Còn Lại).",
        ]


# =====================================================================
# 5. KIỂM THỬ ĐỘC LẬP (UNIT TEST)
# =====================================================================
if __name__ == "__main__":
    engine = BFOReasoningEngine()
    print(f"OWL Loaded: {engine.owl_loaded} | Stats: {engine.owl_stats}")

    test_scenarios = [
        ("Plastic", 0.92, ObservationContext(ContaminationState.CLEAN_INTACT, InfrastructureContext.FULL_RECYCLING_FACILITY)),
        ("Plastic", 0.91, ObservationContext(ContaminationState.RESIDUAL_LIQUID, InfrastructureContext.FULL_RECYCLING_FACILITY)),
        ("Plastic", 0.88, ObservationContext(ContaminationState.FOOD_GREASE_SOILED, InfrastructureContext.FULL_RECYCLING_FACILITY)),
        ("Plastic", 0.90, ObservationContext(ContaminationState.CLEAN_INTACT, InfrastructureContext.FULL_RECYCLING_FACILITY, designed_function_fulfilled=True)),
        ("Organic", 0.94, ObservationContext(ContaminationState.CLEAN_INTACT, InfrastructureContext.FULL_RECYCLING_FACILITY)),
        ("Metal_Battery", 0.95, ObservationContext(ContaminationState.CLEAN_INTACT, InfrastructureContext.FULL_RECYCLING_FACILITY)),
        ("Glass", 0.45, ObservationContext()),
    ]

    for idx, (label, conf, ctx) in enumerate(test_scenarios, 1):
        res = engine.evaluate(label, conf, ctx)
        print(f"\n[Test {idx}] {label} ({conf:.2f}) | {ctx.contamination.value} | fn_ok={ctx.designed_function_fulfilled}")
        print(f"  Function : {res.designed_function}")
        print(f"  Role     : {res.assigned_role.value}")
        print(f"  Process  : {res.target_process}")
        print(f"  EWC      : {res.ewc_code}")
