"""Agent 7: 数据集管理"""

import json
import os
from datetime import datetime

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langgraph_workflow.state import WorkflowState
from langgraph_workflow.agents.helpers import (
    update_workflow_progress,
    update_agent_step,
    update_sample_status,
)
import database
import config
from services import ollama_service


def dataset_manager_agent(state: WorkflowState) -> WorkflowState:
    """数据集管理Agent - 归档样本、生成数据集版本、导出和报告"""
    agent_name = "DatasetManager"
    step_name = "数据集管理"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.93)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        # 归档最终通过的样本
        final_samples = state["completed_samples"]

        for sample in final_samples:
            update_sample_status(sample["sample_id"], "archived")

        # 统计信息
        stats = database.query("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN status='archived' THEN 1 ELSE 0 END) as archived_count,
                SUM(CASE WHEN status='rejected' THEN 1 ELSE 0 END) as rejected_count
            FROM samples WHERE batch_id=%s
        """, (state["batch_id"],))[0]

        # 质检统计
        quality_stats = database.query("""
            SELECT AVG(score) as avg_score, 
                   SUM(CASE WHEN is_pass=1 THEN 1 ELSE 0 END) as pass_count,
                   COUNT(*) as total
            FROM quality_records qr 
            JOIN samples s ON qr.sample_id = s.id 
            WHERE s.batch_id=%s
        """, (state["batch_id"],))[0]

        report_data = {
            "batch_id": state["batch_id"],
            "workflow_run_id": state["workflow_run_id"],
            "total_samples": stats["total"],
            "archived_samples": stats["archived_count"],
            "rejected_samples": stats["rejected_count"],
            "quality_avg_score": round(float(quality_stats.get("avg_score") or 0), 3),
            "quality_pass_count": quality_stats.get("pass_count", 0),
            "production_goal": state["production_goal"],
            "data_modality": state["data_modality"],
            "downstream_task": state["downstream_task"],
            "generated_at": datetime.now().isoformat(),
        }

        # 生成报告摘要
        summary = ollama_service.generate_report_summary(report_data)

        # 保存报告文件
        report_path = os.path.join(config.REPORTS_DIR, f"report_{state['workflow_run_id']}.json")
        with open(report_path, "w") as f:
            json.dump({**report_data, "summary": summary}, f, ensure_ascii=False, indent=2)

        # 创建数据集版本
        version_no = database.query_one(
            "SELECT COALESCE(MAX(version_no),0)+1 as v FROM dataset_versions WHERE batch_id=%s",
            (state["batch_id"],)
        )["v"]

        # 模拟导出目录
        export_dir = os.path.join(config.EXPORTS_DIR, f"dataset_v{version_no}_{state['batch_id']}")
        os.makedirs(export_dir, exist_ok=True)
        # 模拟导出文件
        open(os.path.join(export_dir, "annotations.json"), "w").close()
        open(os.path.join(export_dir, "dataset_manifest.json"), "w").close()

        dv_id = database.execute(
            """INSERT INTO dataset_versions 
               (batch_id, workflow_run_id, version_name, version_no, sample_count, 
                export_path, report_path, statistics, status)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'ready')""",
            (state["batch_id"], state["workflow_run_id"],
             f"v{version_no}", version_no, len(final_samples),
             export_dir, report_path, json.dumps(report_data))
        )

        # 关联样本
        for sample in final_samples:
            database.execute(
                "INSERT INTO dataset_sample_relations (dataset_version_id, sample_id) VALUES (%s,%s)",
                (dv_id, sample["sample_id"])
            )

        # 更新批次状态
        database.execute(
            "UPDATE data_batches SET status='completed', completed_samples=%s WHERE id=%s",
            (len(final_samples), state["batch_id"])
        )

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data={"dataset_version_id": dv_id, **report_data})

        state["report_data"] = report_data
        state["dataset_version_id"] = dv_id
        state["progress"] = 1.0
        state["current_agent"] = agent_name
        state["status"] = "completed"
        state["messages"] = [{
            "agent": agent_name,
            "content": f"数据集版本 v{version_no} 已生成。归档{len(final_samples)}个样本，报告已保存。",
            "timestamp": datetime.now().isoformat()
        }]

        # 更新工作流状态
        database.execute(
            "UPDATE workflow_runs SET status='completed', progress=1.0, finished_at=NOW() WHERE id=%s",
            (state["workflow_run_id"],)
        )

        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
