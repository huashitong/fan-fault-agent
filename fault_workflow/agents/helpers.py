"""公共状态更新与数据加载函数"""

import json
import os
from typing import Dict, List

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import database


def update_agent_step(workflow_run_id: int, agent_name: str, step_name: str,
                      status: str, input_data=None, output_data=None, error_msg=None):
    """记录Agent执行步骤"""
    try:
        database.execute(
            """INSERT INTO agent_steps (workflow_run_id, agent_name, step_name, status,
               input_data, output_data, error_msg, started_at, finished_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,NOW(),NOW())
               ON DUPLICATE KEY UPDATE status=%s, output_data=%s, error_msg=%s, finished_at=NOW()""",
            (workflow_run_id, agent_name, step_name, status,
             json.dumps(input_data) if input_data else None,
             json.dumps(output_data) if output_data else None,
             error_msg, status,
             json.dumps(output_data) if output_data else None,
             error_msg)
        )
    except Exception as e:
        print(f"[DB] 记录Agent步骤失败: {e}")


def update_workflow_progress(workflow_run_id: int, agent: str, step: str, progress: float):
    """更新工作流进度"""
    try:
        database.execute(
            "UPDATE workflow_runs SET current_agent=%s, current_step=%s, progress=%s, updated_at=NOW() WHERE id=%s",
            (agent, step, progress, workflow_run_id)
        )
    except Exception as e:
        print(f"[DB] 更新工作流进度失败: {e}")


def update_sample_status(sample_id: int, status: str, extra: Dict = None):
    """更新样本状态"""
    try:
        if extra:
            sets = ", ".join(f"{k}=%s" for k in extra.keys())
            vals = list(extra.values())
            vals.extend([status, sample_id])
            database.execute(f"UPDATE samples SET {sets}, status=%s, updated_at=NOW() WHERE id=%s", vals)
        else:
            database.execute("UPDATE samples SET status=%s, updated_at=NOW() WHERE id=%s", (status, sample_id))
    except Exception as e:
        print(f"[DB] 更新样本状态失败: {e}")


def load_samples(batch_id: int) -> List[Dict]:
    """加载批次下的样本"""
    return database.query(
        "SELECT id, sample_no, file_name, file_path, file_type, file_size, status FROM samples WHERE batch_id=%s",
        (batch_id,)
    )
