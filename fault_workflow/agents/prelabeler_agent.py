"""Agent 4: 智能预标注"""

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
import config


def prelabeler_agent(state: WorkflowState) -> WorkflowState:
    """多模态智能预标注Agent - 使用AI模型生成初步标注（Demo阶段用模拟结果）"""
    agent_name = "Prelabeler"
    step_name = "智能预标注"

    update_workflow_progress(state["workflow_run_id"], agent_name, step_name, 0.45)
    update_agent_step(state["workflow_run_id"], agent_name, step_name, "running")

    try:
        samples = state["completed_samples"]
        prelabeled = []

        for sample in samples:
            sid = sample["sample_id"]
            update_sample_status(sid, "prelabeling")
            time.sleep(0.08)

            # 模拟预标注结果（后续可接入YOLO/SAM/Grounding DINO）
            prelabel_result = {
                "objects": [
                    {"class": "car", "bbox": [100, 150, 300, 350], "confidence": round(random.uniform(0.7, 0.99), 3)},
                    {"class": "person", "bbox": [50, 80, 150, 280], "confidence": round(random.uniform(0.7, 0.99), 3)},
                ],
                "metadata": {
                    "model": "Simulated-YOLO-SAM",
                    "image_size": [640, 480],
                    "timestamp": datetime.now().isoformat()
                }
            }

            # 保存标注文件到本地
            anno_path = os.path.join(config.ANNOTATIONS_DIR, f"{sid}.json")
            with open(anno_path, "w") as f:
                json.dump(prelabel_result, f, ensure_ascii=False, indent=2)

            # 模拟mask（生成空文件占位）
            mask_path = os.path.join(config.MASKS_DIR, f"{sid}_mask.png")
            open(mask_path, "w").close()

            database.execute(
                "UPDATE samples SET prelabel_result=%s, annotation_path=%s, mask_path=%s WHERE id=%s",
                (json.dumps(prelabel_result), anno_path, mask_path, sid)
            )
            update_sample_status(sid, "prelabeled")
            prelabeled.append(sample)

        update_agent_step(state["workflow_run_id"], agent_name, step_name, "completed",
                          output_data={"prelabeled_count": len(prelabeled)})

        state["completed_samples"] = prelabeled
        state["progress"] = 0.60
        state["current_agent"] = agent_name
        state["messages"] = [{
            "agent": agent_name, "content": f"预标注完成：{len(prelabeled)}个样本",
            "timestamp": datetime.now().isoformat()
        }]
        state["next_agent"] = "Reviewer"
        return state

    except Exception as e:
        update_agent_step(state["workflow_run_id"], agent_name, step_name, "failed", error_msg=str(e))
        state["error"] = str(e)
        state["status"] = "failed"
        return state
