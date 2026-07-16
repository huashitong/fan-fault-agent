"""LangGraph 工作流状态定义"""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
import operator


class SampleInfo(TypedDict):
    sample_id: int
    sample_no: str
    file_path: str
    file_type: str
    status: str


class WorkflowState(TypedDict):
    """LangGraph 全局工作流状态"""
    # 工作流标识
    workflow_run_id: int
    task_id: int
    batch_id: int
    
    # 任务配置
    biz_scene: str
    data_modality: str
    production_goal: str
    downstream_task: str
    output_format: str
    
    # 执行计划
    execution_plan: Optional[Dict[str, Any]]
    
    # 样本列表（使用Annotated + operator.add 实现跨节点累积）
    samples: Annotated[List[SampleInfo], operator.add]
    completed_samples: Annotated[List[SampleInfo], operator.add]
    failed_samples: Annotated[List[SampleInfo], operator.add]
    
    # 当前执行信息
    current_agent: str
    current_step: str
    progress: float
    
    # Agent 间传递的消息
    messages: Annotated[List[Dict[str, Any]], operator.add]
    
    # 条件路由
    next_agent: Optional[str]
    should_skip_review: bool
    should_retry: bool
    retry_count: int
    
    # 报告
    report_data: Optional[Dict[str, Any]]
    dataset_version_id: Optional[int]
    
    # 错误
    error: Optional[str]
    status: str  # pending, running, completed, failed
