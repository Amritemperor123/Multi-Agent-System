import asyncio
import time
import subprocess
import sys
from typing import Any, Dict, Optional
from pydantic import BaseModel
from sqlalchemy import text
from app.database.session import AsyncSessionLocal

class ToolResult(BaseModel):
    output: Any
    error: Optional[str] = None
    status: str = "success" # success, failure, timeout, malformed, empty
    latency_ms: float = 0
    retryable: bool = False

class BaseTool:
    def __init__(self, name: str):
        self.name = name

    async def execute(self, input_data: Any) -> ToolResult:
        start_time = time.time()
        
        if not input_data:
            return ToolResult(output=None, error="Malformed Input: Input is empty", status="malformed", latency_ms=0)

        try:
            result = await asyncio.wait_for(self._run(input_data), timeout=15.0)
            latency = (time.time() - start_time) * 1000
            
            if result is None or (isinstance(result, list) and not result):
                return ToolResult(output=result, error="Empty Result", status="empty", latency_ms=latency, retryable=True)
                
            return ToolResult(output=result, latency_ms=latency)
            
        except asyncio.TimeoutError:
            latency = (time.time() - start_time) * 1000
            return ToolResult(output=None, error="Timeout: Execution exceeded 15s", status="timeout", latency_ms=latency, retryable=True)
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return ToolResult(output=None, error=f"Failure: {str(e)}", status="failure", latency_ms=latency, retryable=False)

    async def _run(self, input_data: Any) -> Any:
        raise NotImplementedError

class WebSearchTool(BaseTool):
    def __init__(self):
        super().__init__("web_search")

    async def _run(self, input_data: Dict[str, Any]) -> Any:
        query = input_data.get("query")
        if not query:
            raise ValueError("Query is required")
        
        # Simulating a more realistic search result
        # In a real app, this would call Tavily, Serper, etc.
        await asyncio.sleep(1) # Network latency simulation
        
        return [
            {
                "title": f"Official documentation for {query}",
                "url": f"https://docs.example.com/search?q={query}",
                "content": f"Detailed technical overview and API reference for {query}.",
                "score": 0.98
            },
            {
                "title": f"Community guide: How to use {query}",
                "url": f"https://blog.example.org/{query}-guide",
                "content": f"A comprehensive tutorial on setting up and optimizing {query} in production.",
                "score": 0.85
            }
        ]

class PythonSandboxTool(BaseTool):
    def __init__(self):
        super().__init__("python_sandbox")

    async def _run(self, input_data: str) -> Any:
        try:
            # We wrap the code to capture the last expression's value if possible
            # But for simplicity, we just run it and capture stdout
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-c", input_data,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=5.0)
            
            return {
                "stdout": stdout.decode().strip(),
                "stderr": stderr.decode().strip(),
                "exit_code": process.returncode
            }
        except asyncio.TimeoutError:
            return {"stdout": "", "stderr": "Timeout", "exit_code": -1}
        except Exception as e:
            return {"stdout": "", "stderr": str(e), "exit_code": 1}

class SQLLookupTool(BaseTool):
    def __init__(self):
        super().__init__("sql_lookup")

    async def _run(self, input_data: str) -> Any:
        # Real SQL execution against the connected DB
        async with AsyncSessionLocal() as session:
            try:
                # Basic protection: only allow SELECT
                if not input_data.strip().upper().startswith("SELECT"):
                    raise ValueError("Only SELECT queries are allowed for safety")
                
                result = await session.execute(text(input_data))
                rows = result.fetchall()
                return [dict(row._mapping) for row in rows]
            except Exception as e:
                raise RuntimeError(f"SQL Error: {str(e)}")

class SelfReflectionTool(BaseTool):
    def __init__(self):
        super().__init__("self_reflection")

    async def _run(self, input_data: Dict[str, Any]) -> Any:
        execution_trace = input_data.get("execution_trace", [])
        
        # Simulating a meta-analysis of the trace
        reflection = {
            "steps_analyzed": len(execution_trace),
            "potential_redundancies": [],
            "confidence_assessment": "High",
            "notes": "Execution follows the expected decomposition graph."
        }
        
        if len(execution_trace) > 5:
            reflection["notes"] = "Complex execution path detected. Ensuring consistency between retrieval and synthesis."
            
        return reflection
