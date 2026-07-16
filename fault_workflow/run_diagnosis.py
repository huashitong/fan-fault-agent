import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = Path(__file__).resolve().parent
DIAGNOSIS_MODEL_DIR = PROJECT_ROOT / "diagnosis_model"
RUNS_DIR = PROJECT_ROOT / "fault_diagnosis" / "runs"
DEFAULT_CHECKPOINT = DIAGNOSIS_MODEL_DIR / "weights" / "test_cwru_wc0_diagnostic.pth"

sys.path.insert(0, str(WORKFLOW_DIR))
sys.path.insert(0, str(DIAGNOSIS_MODEL_DIR))

from infer import load_diagnostic_model, load_signal  # noqa: E402
from deepseek_report import generate_deepseek_report  # noqa: E402


LABELS = {
    0: {"en": "Normal", "zh": "正常"},
    1: {"en": "Inner Race", "zh": "内圈故障"},
    2: {"en": "Outer Race", "zh": "外圈故障"},
    3: {"en": "Ball", "zh": "滚动体故障"},
}


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def make_run_id():
    return "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_data_loader(state):
    input_path = Path(state["input_file"]).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    state["input_file"] = str(input_path)
    state["steps"].append({
        "agent": "DataLoaderAgent",
        "status": "completed",
        "message": f"已确认输入文件: {input_path.name}",
        "timestamp": now_iso(),
    })
    return state


def run_preprocessor(state):
    signal = load_signal(
        state["input_file"],
        mat_key=state.get("mat_key"),
        signal_length=state["signal_length"],
        segment_index=state["segment_index"],
        all_segments=state.get("all_segments", False),
    )
    state["signal_shape"] = list(signal.shape)
    state["_signal"] = signal
    state["steps"].append({
        "agent": "PreprocessorAgent",
        "status": "completed",
        "message": f"信号已整理为模型输入形状 {list(signal.shape)}",
        "timestamp": now_iso(),
    })
    return state


def run_fault_classifier(state):
    device = state["device"]
    model = load_diagnostic_model(state["checkpoint"], device=device)
    x = state["_signal"].to(device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
        pred = prob.argmax(dim=1)

    pred_ids = [int(v) for v in pred.cpu().numpy().tolist()]
    prob_rows = prob.cpu().numpy().tolist()
    avg_prob_tensor = prob.mean(dim=0)
    probabilities = avg_prob_tensor.cpu().numpy().tolist()
    counts = Counter(pred_ids)
    pred_id = int(avg_prob_tensor.argmax().cpu().item())
    label = LABELS.get(pred_id, {"en": f"Class {pred_id}", "zh": f"类别 {pred_id}"})
    window_results = []
    for index, class_id in enumerate(pred_ids):
        row_label = LABELS.get(class_id, {"en": f"Class {class_id}", "zh": f"类别 {class_id}"})
        window_results.append({
            "segment_index": index if state.get("all_segments") else state["segment_index"],
            "fault_id": class_id,
            "fault_type": row_label["en"],
            "fault_type_zh": row_label["zh"],
            "confidence": float(prob_rows[index][class_id]),
        })

    diagnosis = {
        "fault_id": pred_id,
        "fault_type": label["en"],
        "fault_type_zh": label["zh"],
        "confidence": float(probabilities[pred_id]),
        "risk_level": assess_risk(pred_id, float(probabilities[pred_id])),
        "probabilities": {
            LABELS.get(i, {"en": f"Class {i}"})["en"]: float(value)
            for i, value in enumerate(probabilities)
        },
        "probabilities_zh": {
            LABELS.get(i, {"zh": f"类别 {i}"})["zh"]: float(value)
            for i, value in enumerate(probabilities)
        },
        "model": "EncoderCddg + ClassifierCddg",
        "checkpoint": state["checkpoint"],
        "input_file": state["input_file"],
        "mat_key": state.get("mat_key"),
        "signal_length": state["signal_length"],
        "segment_index": state["segment_index"],
        "all_segments": state.get("all_segments", False),
        "window_count": int(len(pred_ids)),
        "class_counts": {
            LABELS.get(i, {"zh": f"类别 {i}"})["zh"]: int(counts.get(i, 0))
            for i in range(len(probabilities))
        },
        "window_results": window_results,
        "signal_shape": state["signal_shape"],
    }

    state["diagnosis"] = diagnosis
    state["steps"].append({
        "agent": "FaultClassifierAgent",
        "status": "completed",
        "message": f"诊断完成: {label['zh']}，置信度 {diagnosis['confidence']:.4f}",
        "timestamp": now_iso(),
    })
    return state


def assess_risk(fault_id, confidence):
    if fault_id == 0:
        return "低"
    if confidence >= 0.90:
        return "高"
    if confidence >= 0.70:
        return "中"
    return "低"


def fault_explanation(fault_id):
    if fault_id == 0:
        return {
            "causes": ["当前窗口未表现出明显轴承故障特征。"],
            "checks": ["继续观察相邻时间窗口。", "保留周期性巡检和趋势分析。"],
            "review": ["如现场仍有异常噪声或温升，建议复核采样点和传感器安装。"],
        }
    if fault_id == 1:
        return {
            "causes": ["轴承内圈磨损或剥落。", "装配偏差导致内圈受力异常。", "润滑不足加速内圈损伤。"],
            "checks": ["检查轴承内圈表面状态。", "检查轴承配合、轴向定位和润滑状态。", "复采高频振动信号确认内圈特征频率。"],
            "review": ["结合转速、负载和温升趋势复核诊断结论。"],
        }
    if fault_id == 2:
        return {
            "causes": ["轴承外圈磨损或剥落。", "安装座松动或局部冲击。", "载荷冲击导致外圈损伤扩展。"],
            "checks": ["检查轴承外圈和安装座紧固状态。", "检查外圈表面剥落和压痕。", "复采相邻窗口并观察外圈故障概率是否持续较高。"],
            "review": ["结合设备运行工况、冲击载荷和历史维修记录复核。"],
        }
    if fault_id == 3:
        return {
            "causes": ["滚动体表面点蚀、剥落或裂纹。", "润滑污染导致滚动体异常冲击。", "保持架或滚道异常引起滚动体载荷波动。"],
            "checks": ["检查滚动体表面损伤。", "检查润滑油脂清洁度和金属磨粒。", "复采不同窗口验证滚动体故障概率。"],
            "review": ["结合冲击脉冲、温度和噪声变化进行复核。"],
        }
    return {
        "causes": ["模型输出未登记类别。"],
        "checks": ["检查模型类别配置。"],
        "review": ["复核模型权重和类别映射。"],
    }


def build_report(diagnosis):
    confidence_pct = diagnosis["confidence"] * 100
    probs = diagnosis["probabilities_zh"]
    sorted_probs = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    lines = [
        "# 轴承故障诊断报告",
        "",
        f"- 输入文件: `{diagnosis['input_file']}`",
        f"- MAT变量: `{diagnosis.get('mat_key') or '自动选择'}`",
        f"- 信号窗口: segment_index={diagnosis['segment_index']}, signal_length={diagnosis['signal_length']}",
        f"- 批量窗口: {'是' if diagnosis.get('all_segments') else '否'}",
        f"- 窗口数量: {diagnosis.get('window_count', 1)}",
        f"- 诊断结论: **{diagnosis['fault_type_zh']}**",
        f"- 置信度: **{confidence_pct:.2f}%**",
        f"- 风险等级: **{diagnosis.get('risk_level', '未知')}**",
        "",
        "## 诊断结论",
        "",
        f"模型判断当前信号主要对应 **{diagnosis['fault_type_zh']}**，平均置信度为 **{confidence_pct:.2f}%**。",
        "",
        "## 概率分布",
        "",
    ]
    for name, value in sorted_probs:
        lines.append(f"- {name}: {value * 100:.4f}%")

    if diagnosis.get("all_segments"):
        lines.extend(["", "## 窗口统计", ""])
        for name, count in diagnosis.get("class_counts", {}).items():
            lines.append(f"- {name}: {count} 个窗口")

    explanation = fault_explanation(diagnosis["fault_id"])
    lines.extend(["", "## 可能原因", ""])
    for item in explanation["causes"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 检查建议", ""])
    for item in explanation["checks"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 复核建议", ""])
    for item in explanation["review"]:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "> 说明: 本报告由诊断模型输出自动生成，适合作为后续 Coze/千问报告生成的结构化输入。",
        "",
    ])
    return "\n".join(lines)


def run_report_agent(state):
    report = build_report(state["diagnosis"])
    state["llm_report_status"] = {
        "enabled": bool(state.get("use_llm_report")),
        "status": "template",
        "fallback": False,
        "error": None,
    }
    if state.get("use_llm_report"):
        llm_result = generate_deepseek_report(state["diagnosis"], report)
        report = llm_result["report"]
        state["llm_report_status"] = {
            "enabled": True,
            "status": llm_result["status"],
            "fallback": llm_result["fallback"],
            "error": llm_result["error"],
        }
    state["report"] = report
    state["steps"].append({
        "agent": "ReportAgent",
        "status": "completed",
        "message": "诊断报告已生成" + ("（DeepSeek增强）" if state.get("use_llm_report") else ""),
        "timestamp": now_iso(),
    })
    return state


def save_outputs(state):
    run_dir = Path(state["run_dir"])
    state_path = run_dir / "state.json"
    result_path = run_dir / "diagnosis_result.json"
    report_path = run_dir / "report.md"

    state_to_save = {k: v for k, v in state.items() if not k.startswith("_") and k != "report"}
    state_to_save["status"] = "completed"
    state_to_save["finished_at"] = now_iso()
    state_to_save["diagnosis_result_path"] = str(result_path)
    state_to_save["report_path"] = str(report_path)

    write_json(result_path, state["diagnosis"])
    write_json(state_path, state_to_save)
    report_path.write_text(state["report"], encoding="utf-8")

    return {
        "run_id": state["run_id"],
        "run_dir": str(run_dir),
        "state_path": str(state_path),
        "diagnosis_result_path": str(result_path),
        "report_path": str(report_path),
        "diagnosis": state["diagnosis"],
    }


def run_workflow(args):
    run_id = args.run_id or make_run_id()
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": "running",
        "started_at": now_iso(),
        "input_file": args.input,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": args.device,
        "mat_key": args.mat_key,
        "signal_length": args.signal_length,
        "segment_index": args.segment_index,
        "all_segments": bool(getattr(args, "all_segments", False)),
        "use_llm_report": bool(getattr(args, "use_llm_report", False)),
        "steps": [],
    }

    try:
        state = run_data_loader(state)
        state = run_preprocessor(state)
        state = run_fault_classifier(state)
        state = run_report_agent(state)
        return save_outputs(state)
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)
        state["finished_at"] = now_iso()
        write_json(run_dir / "state.json", {k: v for k, v in state.items() if not k.startswith("_")})
        raise


def main():
    parser = argparse.ArgumentParser(description="Run local fault diagnosis workflow.")
    parser.add_argument("--input", required=True, help="Signal file: .mat, .npy, .csv, or .txt.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Diagnostic checkpoint path.")
    parser.add_argument("--mat-key", default=None, help="Optional variable name for .mat files.")
    parser.add_argument("--signal-length", type=int, default=2560, help="Model input window length.")
    parser.add_argument("--segment-index", type=int, default=0, help="Window index for long signals.")
    parser.add_argument("--all-segments", action="store_true", help="Run diagnosis on all non-overlapping windows.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    parser.add_argument("--run-id", default=None, help="Optional run id. Defaults to timestamp.")
    parser.add_argument("--use-llm-report", action="store_true", help="Use DeepSeek to rewrite the template report. Requires DEEPSEEK_API_KEY.")
    args = parser.parse_args()

    result = run_workflow(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
