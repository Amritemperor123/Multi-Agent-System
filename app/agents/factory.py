import os
from langchain_openai import ChatOpenAI
from app.context.shared import SharedContext
from app.context.manager import ContextBudgetManager
from app.logging.config import logger

from typing import Any
from app.tools.registry import WebSearchTool, PythonSandboxTool, SQLLookupTool, SelfReflectionTool, ToolResult

from app.database.session import AsyncSessionLocal
from app.database.models import PromptVersion
from sqlalchemy import select

class BaseAgent:
    def __init__(self, agent_id: str, model_name: str = "qwen3-32b-instruct"):
        self.agent_id = agent_id
        self.llm = ChatOpenAI(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
            model=model_name
        )
        self.budget_manager = ContextBudgetManager(model_name)
        self.tools = {
            "web_search": WebSearchTool(),
            "python_sandbox": PythonSandboxTool(),
            "sql_lookup": SQLLookupTool(),
            "self_reflection": SelfReflectionTool()
        }

    async def get_active_prompt(self, default_prompt: str) -> str:
        async with AsyncSessionLocal() as session:
            try:
                result = await session.execute(
                    select(PromptVersion)
                    .where(PromptVersion.agent_id == self.agent_id)
                    .where(PromptVersion.is_active == True)
                    .order_by(PromptVersion.version.desc())
                    .limit(1)
                )
                prompt_v = result.scalar_one_or_none()
                return prompt_v.prompt_text if prompt_v else default_prompt
            except Exception:
                return default_prompt

    async def call_llm(self, prompt: str, context: SharedContext):
        import hashlib
        import json
        import os
        import redis.asyncio as redis
        
        input_hash = hashlib.sha256(prompt.encode()).hexdigest()
        
        # Tracking token usage (estimate for input)
        tokens = len(prompt.split()) * 2 
        await self.budget_manager.track_usage(context, self.agent_id, tokens)
        
        # Setup Redis for token streaming
        redis_client = redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"))
        
        full_content = ""
        try:
            # Notify start of writing
            await redis_client.publish(f"events_{context.job_id}", json.dumps({
                "job_id": context.job_id,
                "event": "agent_writing",
                "agent": self.agent_id
            }))

            async for chunk in self.llm.astream(prompt):
                content = chunk.content
                full_content += content
                # Stream token by token
                await redis_client.publish(f"events_{context.job_id}", json.dumps({
                    "job_id": context.job_id,
                    "event": "token",
                    "agent": self.agent_id,
                    "token": content
                }))
        finally:
            await redis_client.close()

        output_hash = hashlib.sha256(full_content.encode()).hexdigest()
        res_tokens = len(full_content.split()) * 2
        await self.budget_manager.track_usage(context, self.agent_id, res_tokens)
        
        logger.info("LLM call completed", 
                    agent_id=self.agent_id, 
                    input_hash=input_hash, 
                    output_hash=output_hash, 
                    tokens=tokens + res_tokens)
        
        return full_content

    async def call_tool(self, tool_name: str, input_data: Any, context: SharedContext) -> ToolResult:
        import hashlib
        import json
        input_hash = hashlib.sha256(json.dumps(input_data).encode()).hexdigest()
        
        tool = self.tools.get(tool_name)
        if not tool:
            raise ValueError(f"Tool {tool_name} not found")
        
        retries = 0
        max_retries = 2
        last_result = None

        while retries <= max_retries:
            result = await tool.execute(input_data)
            last_result = result
            
            output_hash = hashlib.sha256(json.dumps(result.output).encode()).hexdigest()
            accepted = False
            rejection_reason = None
            
            if result.status == "success" and result.output:
                accepted = True 
            else:
                rejection_reason = result.error or "Empty or insufficient results"
            
            # Record detailed tool call metadata
            tool_call_record = {
                "tool": tool_name,
                "input": input_data,
                "input_hash": input_hash,
                "output": result.output,
                "output_hash": output_hash,
                "status": result.status,
                "latency_ms": result.latency_ms,
                "retry_count": retries,
                "accepted": accepted,
                "rejection_reason": rejection_reason,
                "agent_id": self.agent_id
            }
            context.tool_results.append(tool_call_record)
            
            logger.info("Tool call completed", 
                        agent_id=self.agent_id, 
                        tool=tool_name, 
                        input_hash=input_hash, 
                        output_hash=output_hash,
                        status=result.status)
            
            if accepted:
                logger.info("Tool execution successful", tool=tool_name, retry=retries)
                return result
            
            if not result.retryable:
                logger.warn("Tool failed with non-retryable error", tool=tool_name, error=rejection_reason)
                return result
            
            # Prepare for retry
            retries += 1
            if retries <= max_retries:
                logger.info("Retrying tool execution", tool=tool_name, retry=retries, reason=rejection_reason)
                # Heuristic for refining input on retry
                if tool_name == "web_search" and isinstance(input_data, dict):
                    input_data["query"] = f"Refined search for: {input_data.get('query')}"
                elif tool_name == "sql_lookup":
                    # For SQL, maybe it was a syntax error that LLM can fix? 
                    # For now just log and retry
                    pass

        return last_result or ToolResult(output=None, error="Max retries reached", status="failure")

import json
import re

class DecompositionAgent(BaseAgent):
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        super().__init__("decomposition", model_name)

    async def run(self, context: SharedContext):
        default_prompt = f"""Decompose the following query into typed sub-tasks with explicit dependency graphs.
        Return ONLY a JSON object with this schema:
        {{
            "tasks": [
                {{"id": "t1", "type": "retrieval", "depends_on": []}},
                {{"id": "t2", "type": "critique", "depends_on": ["t1"]}}
            ]
        }}
        
        QUERY: {context.user_query}
        """
        active_prompt = await self.get_active_prompt(default_prompt)
        result = await self.call_llm(active_prompt, context)
        
        try:
            match = re.search(r'(\{.*\})', result, re.DOTALL)
            if match:
                context.task_graph = json.loads(match.group(1))
            else:
                context.task_graph = {"tasks": []}
        except Exception as e:
            logger.error("Failed to parse decomposition output", error=str(e))
            context.task_graph = {"tasks": []}
            
        return context

class RetrievalAgent(BaseAgent):
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        super().__init__("retrieval", model_name)

    async def run(self, context: SharedContext):
        # 1. First Hop: Web Search
        search_res = await self.call_tool("web_search", {"query": context.user_query}, context)
        context.retrieved_chunks.append({"source": "web", "content": search_res.output})
        
        # 2. Second Hop: Informed SQL Generation (Multi-hop)
        # We use the web search results to inform the SQL query
        sql_prompt = f"""Based on these web search results: {search_res.output}
        
        Generate a single SQL SELECT query to find deep technical details or historical logs related to: "{context.user_query}"
        The database has the following tables:
        - jobs (id, query, status, created_at)
        - tool_calls (id, job_id, tool_name, input, output, latency_ms)
        - traces (id, job_id, agent_id, event_type, content)
        
        Return ONLY the SQL string.
        """
        sql_query = await self.call_llm(sql_prompt, context)
        # Basic cleanup of LLM output
        sql_query = sql_query.strip().replace("```sql", "").replace("```", "").strip()
        
        if sql_query.upper().startswith("SELECT"):
            sql_res = await self.call_tool("sql_lookup", sql_query, context)
            context.retrieved_chunks.append({"source": "sql", "content": sql_res.output})
        
        # 3. Final Multi-hop Reasoning
        default_prompt = f"Perform multi-hop reasoning across these different sources to form a comprehensive answer: {context.retrieved_chunks}"
        active_prompt = await self.get_active_prompt(default_prompt)
        result = await self.call_llm(active_prompt, context)
        context.retrieved_chunks.append({"agent_reasoning": result})
        return context

class CritiqueAgent(BaseAgent):
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        super().__init__("critique", model_name)

    async def run(self, context: SharedContext):
        default_prompt = f"""Critique the following outputs. 
        For every claim made, assign a confidence score (0-1) and flag specific spans of text you disagree with.
        
        OUTPUTS TO CRITIQUE:
        {context.execution_trace}
        """
        active_prompt = await self.get_active_prompt(default_prompt)
        result = await self.call_llm(active_prompt, context)
        context.critique_results.append({"critique": result})
        return context

class SynthesisAgent(BaseAgent):
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        super().__init__("synthesis", model_name)

    async def run(self, context: SharedContext):
        reflection_res = await self.call_tool("self_reflection", {"execution_trace": context.execution_trace}, context)
        
        default_prompt = f"""Synthesize a final answer based on all agent outputs and resolve contradictions.
        
        REFLECTION ON CONTRADICTIONS:
        {reflection_res.output}
        
        EXECUTION TRACE:
        {context.execution_trace}
        
        CRITIQUE RESULTS:
        {context.critique_results}
        
        Produce a final answer with a provenance map linking every sentence to its source agent and source chunk.
        """
        active_prompt = await self.get_active_prompt(default_prompt)
        result = await self.call_llm(active_prompt, context)
        context.final_answer = result
        return context
