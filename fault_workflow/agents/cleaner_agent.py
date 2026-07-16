"""Agent 3: 数据清洗"""

import json
import os
import random
import time
from datetime import datetime

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langgraph_workflow.state import WorkflowState
from langgraph_workflow.agents.helpers import (
    update_workflow_progress,
    update_agent_step,
    update_sample_status,
)
from services import ollama_service


def cleaner_agent(state: WorkflowState) -> WorkflowState:
    """数据清洗Agent - 去重、去模糊、格式校验、异常检测"""
    agent_name = "Cleaner"
    step_name = "数据清洗"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.30)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        samples = state["completed_samples"]
        passed = []
        failed = []

        for sample in samples:
            sid = sample["sample_id"]
            update_sample_status(sid, "cleaning")
            time.sleep(0.05)

            # 模拟清洗逻辑：95%通过率
            if random.random() < 0.95:
                update_sample_status(sid, "cleaned")
                passed.append(sample)
            else:
                # 模拟低质量样本
                update_sample_status(sid, "rejected", extra={
                    "error_msg": "图像质量过低（模拟），分辨率不足或模糊度过高"
                })
                failed.append(sample)

        # 质量总结
        quality_summary = {
            "total": len(samples), "passed": len(passed), "failed": len(failed),
            "pass_rate": round(len(passed) / max(len(samples), 1), 3)
        }

        summary_text = ollama_service.summarize_quality_issues([
            {"type": "low_resolution", "count": len(failed), "suggestion": "建议移除低分辨率样本"}
        ])

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data={**quality_summary, "summary": summary_text})

        state["completed_samples"] = passed
        state["failed_samples"] = failed
        state["progress"] = 0.40
        state["current_agent"] = agent_name
        state["messages"] = [{
            "agent": agent_name, "content": f"清洗完成：通过{len(passed)}个，拒绝{len(failed)}个",
            "timestamp": datetime.now().isoformat()
        }]
        state["next_agent"] = "Prelabeler"
        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
