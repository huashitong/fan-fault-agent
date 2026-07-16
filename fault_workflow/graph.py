"""LangGraph 工作流图定义与执行器

多Agent编排流程：
TaskPlanner -> Preprocessor -> Cleaner -> Prelabeler -> Reviewer -> QualityChecker
                                                                    ├─(pass)─> DatasetManager
                                                                    └─(fail)─> Prelabeler (回流)
"""

import json
import threading
from typing import Dict, Any
from datetime import datetime

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import database
from langgraph_workflow.state import WorkflowState
from langgraph_workflow.agents import (
    task_planner_agent,
    preprocessor_agent,
    cleaner_agent,
    prelabeler_agent,
    reviewer_agent,
    quality_checker_agent,
    dataset_manager_agent,
    should_retry_prelabel,
)


def build_workflow():
    """构建LangGraph工作流图（简化版：使用函数链式调用模拟Graph执行）"""
    # 注意：完整实现需要使用 langgraph 库的 StateGraph。
    # 这里提供一个基于链式调用的轻量实现，避免依赖复杂的库。
    # 如需使用完整LangGraph，请取消下方注释：
    
    # from langgraph.graph import StateGraph, END
    # from langgraph.checkpoint.memory import MemorySaver
    # 
    # graph = StateGraph(WorkflowState)
    # 
    # graph.add_node("task_planner", task_planner_agent)
    # graph.add_node("preprocessor", preprocessor_agent)
    # graph.add_node("cleaner", cleaner_agent)
    # graph.add_node("prelabeler", prelabeler_agent)
    # graph.add_node("reviewer", reviewer_agent)
    # graph.add_node("quality_checker", quality_checker_agent)
    # graph.add_node("dataset_manager", dataset_manager_agent)
    # 
    # graph.set_entry_point("task_planner")
    # 
    # graph.add_edge("task_planner", "preprocessor")
    # graph.add_edge("preprocessor", "cleaner")
    # graph.add_edge("cleaner", "prelabeler")
    # graph.add_edge("prelabeler", "reviewer")
    # graph.add_edge("reviewer", "quality_checker")
    # 
    # graph.add_conditional_edges(
    #     "quality_checker",
    #     should_retry_prelabel,
    #     {"Prelabeler": "prelabeler", "DatasetManager": "dataset_manager"}
    # )
    # 
    # graph.add_edge("dataset_manager", END)
    # 
    # memory = MemorySaver()
    # app = graph.compile(checkpointer=memory)
    # return app
    
    return None


def execute_workflow_sync(workflow_run_id: int, task_id: int, batch_id: int,
                          biz_scene: str, data_modality: str,
                          production_goal: str, downstream_task: str,
                          output_format: str):
    """
    同步执行工作流（使用链式调用模拟LangGraph编排）
    
    实际生产环境应使用 build_workflow() 返回的编译Graph，
    并通过 app.invoke() / app.stream() 执行。
    """
    # 初始化状态
    state: WorkflowState = {
        "workflow_run_id": workflow_run_id,
        "task_id": task_id,
        "batch_id": batch_id,
        "biz_scene": biz_scene,
        "data_modality": data_modality,
        "production_goal": production_goal,
        "downstream_task": downstream_task,
        "output_format": output_format,
        "execution_plan": None,
        "samples": [],
        "completed_samples": [],
        "failed_samples": [],
        "current_agent": "",
        "current_step": "",
        "progress": 0.0,
        "messages": [],
        "next_agent": None,
        "should_skip_review": False,
        "should_retry": False,
        "retry_count": 0,
        "report_data": None,
        "dataset_version_id": None,
        "error": None,
        "status": "pending",
    }

    try:
        # 更新工作流状态为运行中
        database.execute(
            "UPDATE workflow_runs SET status='running', started_at=NOW() WHERE id=%s",
            (workflow_run_id,)
        )
        database.execute(
            "UPDATE data_batches SET status='processing' WHERE id=%s", (batch_id,)
        )

        # === LangGraph执行链路 ===
        # 每个Agent节点按序执行，条件路由由Agent返回的next_agent决定
        
        # 1. 任务规划
        state = task_planner_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 2. 预处理
        state = preprocessor_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 3. 数据清洗
        state = cleaner_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 4. 预标注（首次）
        state = prelabeler_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 5. 审核
        state = reviewer_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 6. 质检（含回流逻辑）
        state = quality_checker_agent(state)
        if state["status"] == "failed":
            _handle_failure(workflow_run_id, batch_id, state["error"])
            return

        # 条件跳转：是否需要回流到预标注
        max_retry = 2
        while state.get("should_retry") and state.get("retry_count", 0) <= max_retry:
            # 回流：重新预标注 → 重新审核 → 重新质检
            # 重置状态
            state["should_retry"] = False
            state["should_skip_review"] = False

            state = prelabeler_agent(state)
            if state["status"] == "failed":
                _handle_failure(workflow_run_id, batch_id, state["error"])
                return

            state = reviewer_agent(state)
            if state["status"] == "failed":
                _handle_failure(workflow_run_id, batch_id, state["error"])
                return

            state = quality_checker_agent(state)
            if state["status"] == "failed":
                _handle_failure(workflow_run_id, batch_id, state["error"])
                return

        # 最终仍有未通过的样本，强制标记为失败
        if state.get("failed_samples"):
            for s in state["failed_samples"]:
                database.execute(
                    "UPDATE samples SET status='rejected', error_msg='多次回流后仍未通过质检' WHERE id=%s",
                    (s["sample_id"],)
                )

        # 7. 数据集管理（最终节点）
        # 将最终通过的样本赋给completed_samples
        state = dataset_manager_agent(state)

    except Exception as e:
        _handle_failure(workflow_run_id, batch_id, str(e))


def _handle_failure(workflow_run_id: int, batch_id: int, error: str):
    """处理工作流失败"""
    database.execute(
        "UPDATE workflow_runs SET status='failed', error_msg=%s, finished_at=NOW() WHERE id=%s",
        (error, workflow_run_id)
    )
    database.execute(
        "UPDATE data_batches SET status='failed' WHERE id=%s", (batch_id,)
    )


def start_workflow_async(workflow_run_id: int, task_id: int, batch_id: int,
                         biz_scene: str, data_modality: str,
                         production_goal: str, downstream_task: str,
                         output_format: str):
    """异步启动工作流"""
    thread = threading.Thread(
        target=execute_workflow_sync,
        args=(workflow_run_id, task_id, batch_id,
              biz_scene, data_modality, production_goal, downstream_task, output_format),
        daemon=True
    )
    thread.start()
    return thread
