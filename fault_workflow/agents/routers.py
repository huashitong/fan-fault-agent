"""路由函数 - 条件跳转与错误处理"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langgraph_workflow.state import WorkflowState


def should_retry_prelabel(state: WorkflowState) -> str:
    """判断是否需要回流到预标注"""
    if state.get("should_retry") and state.get("retry_count", 0) <= 2:
        return "Prelabeler"
    return "DatasetManager"


def check_error(state: WorkflowState) -> str:
    """错误处理路由"""
    if state.get("error"):
        return "__end__"
    return state.get("next_agent", "Preprocessor")
