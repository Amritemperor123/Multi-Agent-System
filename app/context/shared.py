from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class SharedContext(BaseModel):
    job_id: str
    user_query: str
    task_graph: Dict[str, Any] = Field(default_factory=dict)
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    critique_results: List[Dict[str, Any]] = Field(default_factory=list)
    synthesis_output: Dict[str, Any] = Field(default_factory=dict)
    provenance_map: Dict[str, Any] = Field(default_factory=dict)
    token_usage: Dict[str, int] = Field(default_factory=dict)
    policy_violations: List[Dict[str, Any]] = Field(default_factory=list)
    execution_trace: List[Dict[str, Any]] = Field(default_factory=list)
    retries: Dict[str, int] = Field(default_factory=dict)
    current_agent: Optional[str] = None
    next_agent: Optional[str] = None
    budget_remaining: int = 100000 # Default budget
    final_answer: Optional[str] = None
