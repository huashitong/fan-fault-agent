import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import db
from fault_workflow.run_diagnosis import DEFAULT_CHECKPOINT, RUNS_DIR, run_workflow
from diagnosis_model.infer import describe_mat_variables


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "fault_diagnosis" / "uploads" / "api"
DIAGNOSABLE_SUFFIXES = {".mat", ".npy", ".csv", ".txt"}
UPLOAD_SUFFIXES = DIAGNOSABLE_SUFFIXES | {".cls"}


app = FastAPI(title="Fault Diagnosis API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_optional_text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "fault-diagnosis",
        "supported_inputs": sorted(DIAGNOSABLE_SUFFIXES),
        "supported_uploads": sorted(UPLOAD_SUFFIXES),
        "deepseek_configured": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
        "deepseek_model": os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    }


@app.on_event("startup")
def startup():
    db.init_db()


@app.post("/api/fault/mat-keys")
async def mat_keys(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".mat":
        raise HTTPException(status_code=400, detail="仅支持 .mat 文件")

    upload_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    save_dir = UPLOAD_DIR / "mat_keys" / upload_id
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / Path(file.filename).name
    with save_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        data = describe_mat_variables(save_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MAT 文件解析失败: {exc}") from exc

    return {"code": 0, "data": data}


@app.post("/api/fault/diagnose-file")
async def diagnose_file(
    file: UploadFile = File(...),
    mat_key: Optional[str] = Form(None),
    signal_length: int = Form(2560),
    segment_index: int = Form(0),
    all_segments: bool = Form(False),
    device: str = Form("cpu"),
    use_llm_report: bool = Form(False),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in DIAGNOSABLE_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 .mat/.npy/.csv/.txt 文件")

    upload_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    save_dir = UPLOAD_DIR / upload_id
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / Path(file.filename).name

    with save_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    file_id = db.insert_file(file.filename, str(save_path), suffix, save_path.stat().st_size, source="diagnose-file")

    args = SimpleNamespace(
        input=str(save_path),
        checkpoint=str(DEFAULT_CHECKPOINT),
        mat_key=_clean_optional_text(mat_key),
        signal_length=signal_length,
        segment_index=segment_index,
        all_segments=all_segments,
        device=device,
        run_id=None,
        use_llm_report=use_llm_report,
    )

    try:
        result = run_workflow(args)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"诊断失败: {exc}") from exc
    db.insert_run_from_result(result, file_id=file_id)

    report_path = Path(result["report_path"])
    result["report"] = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    return {
        "code": 0,
        "message": "诊断完成",
        "data": result,
    }


@app.post("/api/fault/batch-diagnose")
async def batch_diagnose(
    files: list[UploadFile] = File(...),
    mat_key: Optional[str] = Form(None),
    signal_length: int = Form(2560),
    segment_index: int = Form(0),
    all_segments: bool = Form(False),
    device: str = Form("cpu"),
    use_llm_report: bool = Form(False),
):
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    save_dir = UPLOAD_DIR / "batch" / batch_id
    save_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for file in files:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": "仅支持 .mat/.npy/.csv/.txt/.cls 文件",
            })
            continue

        save_path = save_dir / Path(file.filename).name
        with save_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        file_id = db.insert_file(file.filename, str(save_path), suffix, save_path.stat().st_size, source="batch")

        if suffix == ".cls":
            results.append({
                "filename": file.filename,
                "file_id": file_id,
                "status": "saved",
                "message": ".cls 文件已保存入库，当前诊断模型不直接推理该格式。",
            })
            continue

        args = SimpleNamespace(
            input=str(save_path),
            checkpoint=str(DEFAULT_CHECKPOINT),
            mat_key=_clean_optional_text(mat_key),
            signal_length=signal_length,
            segment_index=segment_index,
            all_segments=all_segments,
            device=device,
            run_id=None,
            use_llm_report=use_llm_report,
        )
        try:
            result = run_workflow(args)
            report_path = Path(result["report_path"])
            result["report"] = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
            db.insert_run_from_result(result, file_id=file_id)
            results.append({
                "filename": file.filename,
                "file_id": file_id,
                "status": "completed",
                "result": result,
            })
        except Exception as exc:
            results.append({
                "filename": file.filename,
                "file_id": file_id,
                "status": "failed",
                "error": str(exc),
            })

    return {
        "code": 0,
        "message": "批量处理完成",
        "data": {
            "batch_id": batch_id,
            "items": results,
            "total": len(results),
        },
    }


@app.post("/api/fault/diagnose-path")
def diagnose_path(
    input_path: str = Form(...),
    mat_key: Optional[str] = Form(None),
    signal_length: int = Form(2560),
    segment_index: int = Form(0),
    all_segments: bool = Form(False),
    device: str = Form("cpu"),
    use_llm_report: bool = Form(False),
):
    path = Path(input_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="输入文件不存在")
    if path.suffix.lower() not in DIAGNOSABLE_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 .mat/.npy/.csv/.txt 文件")

    args = SimpleNamespace(
        input=str(path),
        checkpoint=str(DEFAULT_CHECKPOINT),
        mat_key=_clean_optional_text(mat_key),
        signal_length=signal_length,
        segment_index=segment_index,
        all_segments=all_segments,
        device=device,
        run_id=None,
        use_llm_report=use_llm_report,
    )

    try:
        result = run_workflow(args)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"诊断失败: {exc}") from exc
    db.insert_run_from_result(result, file_id=None)

    report_path = Path(result["report_path"])
    result["report"] = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    return {
        "code": 0,
        "message": "诊断完成",
        "data": result,
    }


@app.get("/api/fault/runs/{run_id}")
def get_run(run_id: str):
    run_dir = RUNS_DIR / run_id
    state_path = run_dir / "state.json"
    result_path = run_dir / "diagnosis_result.json"
    report_path = run_dir / "report.md"

    if not state_path.exists():
        raise HTTPException(status_code=404, detail="诊断记录不存在")

    return {
        "code": 0,
        "data": {
            "run_id": run_id,
            "state": _load_json(state_path),
            "diagnosis": _load_json(result_path) if result_path.exists() else None,
            "report": report_path.read_text(encoding="utf-8") if report_path.exists() else "",
        },
    }


@app.get("/api/fault/runs")
def list_runs():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for run_dir in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        state_path = run_dir / "state.json"
        if not state_path.exists():
            continue
        state = _load_json(state_path)
        diagnosis = state.get("diagnosis") or {}
        items.append({
            "run_id": run_dir.name,
            "status": state.get("status"),
            "started_at": state.get("started_at"),
            "finished_at": state.get("finished_at"),
            "fault_type_zh": diagnosis.get("fault_type_zh"),
            "confidence": diagnosis.get("confidence"),
            "risk_level": diagnosis.get("risk_level"),
            "window_count": diagnosis.get("window_count"),
        })
    return {"code": 0, "data": {"items": items, "total": len(items)}}


@app.get("/api/db/files")
def db_files(limit: int = 100):
    return {"code": 0, "data": {"items": db.list_files(limit=limit)}}


@app.get("/api/db/runs")
def db_runs(limit: int = 100):
    return {"code": 0, "data": {"items": db.list_runs(limit=limit)}}
