"""Agent 6: 标注质检与回流"""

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
import database


def quality_checker_agent(state: WorkflowState) -> WorkflowState:
    """标注质检与回流Agent - 质检标注结果，不通过则回流到预标注"""
    agent_name = "QualityChecker"
    step_name = "标注质检与回流"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.80)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        samples = state["completed_samples"]
        passed = []
        failed = []

        for sample in samples:
            sid = sample["sample_id"]
            update_sample_status(sid, "quality_check")
            time.sleep(0.05)

            # 模拟质检逻辑：80%直接通过
            score = round(random.uniform(0.6, 1.0), 3)
            is_pass = score >= 0.75

            quality_result = {
                "score": score,
                "is_pass": is_pass,
                "issues": [] if is_pass else [
                    {"type": "bbox_offset", "severity": "minor", "description": "边界框轻微偏移"},
                ],
                "suggestion": "" if is_pass else "建议重新标注边界框",
            }

            # 保存质检记录
            database.execute(
                """INSERT INTO quality_records (sample_id, workflow_run_id, inspector, score, is_pass, issues, suggestion)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (sid, state["workflow_run_id"], "QC-Agent", score, is_pass,
                 json.dumps(quality_result["issues"]),
                 quality_result["suggestion"])
            )

            if is_pass:
                update_sample_status(sid, "passed", extra={
                    "quality_result": json.dumps(quality_result)
                })
                passed.append(sample)
            else:
                update_sample_status(sid, "rejected", extra={
                    "quality_result": json.dumps(quality_result),
                    "error_msg": f"质检未通过，分数：{score}"
                })
                failed.append(sample)

        quality_summary = {
            "total": len(samples), "passed": len(passed), "failed": len(failed),
            "pass_rate": round(len(passed) / max(len(samples), 1), 3),
            "avg_score": round(sum(
                json.loads(database.query_one(
                    "SELECT quality_result FROM samples WHERE id=%s", (s["sample_id"],)
                ).get("quality_result", "{}")).get("score", 0)
                for s in samples
            ) / max(len(samples), 1), 3)
        }

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data=quality_summary)

        state["completed_samples"] = passed
        state["failed_samples"] = failed
        state["progress"] = 0.90
        state["current_agent"] = agent_name
        state["messages"] = [{
            "agent": agent_name, "content": f"质检完成：通过{len(passed)}个，不通过{len(failed)}个，通过率{quality_summary['pass_rate']*100:.1f}%",
            "timestamp": datetime.now().isoformat()
        }]

        # 条件路由：是否有样本需要回流
        if failed and not state.get("should_retry"):
            # 第一次失败，回流到预标注
            state["should_retry"] = True
            state["retry_count"] = 1
            state["next_agent"] = "Prelabeler"
            state["messages"].append({
                "agent": agent_name, "content": f"检测到{len(failed)}个未通过样本，将回流至预标注Agent重新处理",
                "timestamp": datetime.now().isoformat()
            })
        else:
            state["next_agent"] = "DatasetManager"

        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
