"""Agent 2: 多模态预处理"""

import json
import os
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
import config


def preprocessor_agent(state: WorkflowState) -> WorkflowState:
    """多模态预处理Agent - 格式校验、转码、视频抽帧、生成缩略图"""
    agent_name = "Preprocessor"
    step_name = "多模态预处理"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.15)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        samples = state["samples"]
        completed = []

        for i, sample in enumerate(samples):
            sid = sample["sample_id"]
            update_sample_status(sid, "preprocessing")

            # 模拟预处理耗时
            time.sleep(0.1)

            if sample["file_type"] == "video":
                # 视频抽帧模拟
                frame_dir = os.path.join(config.FRAMES_DIR, str(sid))
                os.makedirs(frame_dir, exist_ok=True)
                # 模拟生成10帧
                for f in range(10):
                    open(os.path.join(frame_dir, f"frame_{f:04d}.jpg"), "w").close()

                database.execute(
                    "UPDATE samples SET frame_count=%s, preview_path=%s, thumbnail_path=%s WHERE id=%s",
                    (10, frame_dir, frame_dir, sid)
                )

            # 生成webp预览图和缩略图（模拟）
            preview_path = os.path.join(config.PREVIEWS_DIR, f"{sid}.webp")
            thumb_path = os.path.join(config.THUMBNAILS_DIR, f"{sid}_thumb.webp")
            open(preview_path, "w").close()
            open(thumb_path, "w").close()

            database.execute(
                "UPDATE samples SET preview_path=%s, thumbnail_path=%s WHERE id=%s",
                (preview_path, thumb_path, sid)
            )

            update_sample_status(sid, "preprocessed")
            completed.append(sample)

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data={"processed": len(completed)})

        state["completed_samples"] = completed
        state["progress"] = 0.25
        state["current_agent"] = agent_name
        state["messages"] = [{
            "agent": agent_name, "content": f"预处理完成，处理{len(completed)}个样本",
            "timestamp": datetime.now().isoformat()
        }]
        state["next_agent"] = "Cleaner"
        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
