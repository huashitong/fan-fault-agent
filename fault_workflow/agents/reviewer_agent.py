"""Agent 5: 审核协同"""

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
from services import ollama_service


def reviewer_agent(state: WorkflowState) -> WorkflowState:
    """审核协同Agent - 人工审核预标注结果，支持审核建议生成"""
    agent_name = "Reviewer"
    step_name = "审核协同"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.65)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        samples = state["completed_samples"]

        for sample in samples:
            sid = sample["sample_id"]
            update_sample_status(sid, "reviewing")

            # 为每个样本生成审核建议（通过Ollama）
            sample_data = database.query_one("SELECT prelabel_result, file_name FROM samples WHERE id=%s", (sid,))
            if sample_data:
                suggestion = ollama_service.generate_review_suggestion({
                    "sample_no": sample["sample_no"],
                    "file_name": sample_data.get("file_name", ""),
                    "prelabel_result": sample_data.get("prelabel_result", "")
                })

                # 保存审核建议到review_records
                database.execute(
                    """INSERT INTO review_records (sample_id, workflow_run_id, reviewer, action, comment)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (sid, state["workflow_run_id"], "AI-Assistant", "modify", suggestion)
                )

            update_sample_status(sid, "reviewed")

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data={"reviewed_count": len(samples)})

        state["progress"] = 0.75
        state["current_agent"] = agent_name
        state["messages"] = [{
            "agent": agent_name, "content": f"审核建议已生成，等待人工确认。审核样本数：{len(samples)}",
            "timestamp": datetime.now().isoformat()
        }]
        state["next_agent"] = "QualityChecker"
        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
