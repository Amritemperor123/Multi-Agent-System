import os
from langchain_openai import ChatOpenAI
from app.context.shared import SharedContext
from typing import Dict, Any
from app.logging.config import logger

class ContextBudgetManager:
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        self.llm = ChatOpenAI(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
            model=model_name
        )

    async def track_usage(self, context: SharedContext, agent_id: str, tokens: int):
        context.token_usage[agent_id] = context.token_usage.get(agent_id, 0) + tokens
        context.budget_remaining -= tokens
        
        # Check if we need to compress (e.g., if remaining budget is less than 20% of initial)
        if context.budget_remaining < 20000:
            logger.info("Budget low, triggering compression", agent_id=agent_id, budget_remaining=context.budget_remaining)
            await self.compress_context(context)

        if context.budget_remaining < 0:
            violation = {
                "type": "budget_overflow",
                "details": f"Agent {agent_id} exceeded budget. Remaining: {context.budget_remaining}",
                "timestamp": context.job_id # placeholder or use real timestamp
            }
            context.policy_violations.append(violation)
            logger.error("Policy violation: budget_overflow", agent_id=agent_id, job_id=context.job_id)

    async def compress_context(self, context: SharedContext):
        """
        Compress context: Lossless for structured data, lossy for conversational filler.
        """
        # Preserving structured data
        structured_data = {
            "tool_results": context.tool_results,
            "retrieved_chunks": context.retrieved_chunks,
            "task_graph": context.task_graph,
            "critique_results": context.critique_results
        }
        
        # Compressing execution trace (conversational filler/reasoning)
        trace_to_compress = context.execution_trace
        
        prompt = f"""Compress the following execution reasoning and history while preserving ALL technical details and facts.
        DO NOT lose any information about tool outcomes, citations, or logical conclusions.
        Only remove redundant conversational transitions and filler.
        
        HISTORY TO COMPRESS:
        {trace_to_compress}
        """
        
        response = await self.llm.ainvoke(prompt)
        
        # Replace trace with compressed version (keeping it in the trace format)
        context.execution_trace = [{"agent_id": "compression_agent", "output": response.content}]
        # Update budget after compression (reclaim some)
        context.budget_remaining += 5000 
        logger.info("Context compression complete", reclaimed_budget=5000)

    def check_budget(self, context: SharedContext, requested: int) -> bool:
        return context.budget_remaining >= requested
