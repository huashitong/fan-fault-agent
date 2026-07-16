"""Agent 1: 任务规划与流程编排"""

import json
import os
from datetime import datetime

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langgraph_workflow.state import WorkflowState, SampleInfo
from langgraph_workflow.agents.helpers import (
    update_workflow_progress,
    update_agent_step,
    load_samples,
)
from services import ollama_service


def task_planner_agent(state: WorkflowState) -> WorkflowState:
    """任务规划与流程编排Agent - 根据数据生产目标生成执行计划"""
    agent_name = "TaskPlanner"
    step_name = "任务规划"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.05)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        task_info = {
            "biz_scene": state["biz_scene"],
            "data_modality": state["data_modality"],
            "production_goal": state["production_goal"],
            "downstream_task": state["downstream_task"],
            "output_format": state["output_format"],
            "sample_count": len(state.get("samples", [])),
        }

        # 调用Ollama生成执行计划
        execution_plan = ollama_service.generate_task_plan(task_info)

        # 加载样本列表
        samples = load_samples(state["batch_id"])
        sample_list = [
            SampleInfo(
                sample_id=s["id"], sample_no=s["sample_no"],
                file_path=s["file_path"], file_type=s["file_type"],
                status=s["status"]
            ) for s in samples
        ]

        update_agent_step(state["workflow_run_id"], agent_name, step_name,
                          "completed", input_data=task_info, output_data=execution_plan)

        state["execution_plan"] = execution_plan
        state["samples"] = sample_list
        state["current_agent"] = agent_name
        state["current_step"] = step_name
        state["progress"] = 0.1
        state["messages"] = [{
            "agent": agent_name, "content": f"执行计划已生成: {execution_plan.get('plan_name', '')}",
            "timestamp": datetime.now().isoformat()
        }]
        state["next_agent"] = "Preprocessor"
        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
