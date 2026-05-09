import os
import json
import asyncio
from celery import Celery
from app.orchestration.graph import app_graph
from app.context.shared import SharedContext
from app.database.session import engine, AsyncSessionLocal
from app.database.models import Base, Job, Trace, ToolCall, PolicyViolation
from app.logging.config import logger
from dotenv import load_dotenv
import redis.asyncio as redis

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "worker",
    broker=REDIS_URL,
    backend=REDIS_URL
)

async def _process_query(job_id: str, query: str):
    # Ensure tables exist (worker might start before API)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        
    context = SharedContext(job_id=job_id, user_query=query)
    redis_client = redis.from_url(REDIS_URL)
    
    # Track saved tool calls to avoid duplicates
    saved_tool_call_count = 0
    saved_violation_count = 0

    try:
        await redis_client.publish(f"events_{job_id}", json.dumps({"job_id": job_id, "event": "started"}))
        
        async for event in app_graph.astream({"context": context}, stream_mode="updates"):
            node_name = list(event.keys())[0]
            agent_context = event[node_name]["context"]
            
            payload = {
                "job_id": job_id,
                "agent": node_name,
                "event": "node_complete",
                "budget_remaining": agent_context.budget_remaining,
                "last_action": agent_context.execution_trace[-1] if agent_context.execution_trace else None,
                "tool_calls": agent_context.tool_results[-1] if agent_context.tool_results else None
            }
            
            await redis_client.publish(f"events_{job_id}", json.dumps(payload))
            
            async with AsyncSessionLocal() as session:
                # 1. Save Trace
                trace_entry = Trace(
                    job_id=job_id,
                    agent_id=node_name,
                    event_type="node_complete",
                    content=payload
                )
                session.add(trace_entry)
                
                # 2. Save NEW Tool Calls
                new_tool_results = agent_context.tool_results[saved_tool_call_count:]
                for tool_res in new_tool_results:
                    tool_entry = ToolCall(
                        job_id=job_id,
                        tool_name=tool_res["tool"],
                        input=tool_res["input"],
                        output=tool_res["output"],
                        latency_ms=tool_res["latency_ms"],
                        accepted=tool_res["accepted"]
                    )
                    session.add(tool_entry)
                saved_tool_call_count = len(agent_context.tool_results)

                # 3. Save NEW Policy Violations
                new_violations = agent_context.policy_violations[saved_violation_count:]
                for violation in new_violations:
                    v_entry = PolicyViolation(
                        job_id=job_id,
                        agent_id=node_name,
                        violation_type=violation.get("type", "unknown"),
                        details=violation.get("details", "")
                    )
                    session.add(v_entry)
                saved_violation_count = len(agent_context.policy_violations)
                    
                await session.commit()

        async with AsyncSessionLocal() as session:
            job_update = await session.get(Job, job_id)
            if job_update:
                job_update.status = "completed"
                await session.commit()
        
        await redis_client.publish(f"events_{job_id}", json.dumps({"job_id": job_id, "event": "completed"}))

    except Exception as e:
        logger.error("Error during graph execution in worker", error=str(e), job_id=job_id)
        await redis_client.publish(f"events_{job_id}", json.dumps({"job_id": job_id, "event": "error", "message": str(e)}))
        async with AsyncSessionLocal() as session:
            job_update = await session.get(Job, job_id)
            if job_update:
                job_update.status = "failed"
                await session.commit()
    finally:
        await redis_client.close()

@celery_app.task(name="process_query")
def process_query_task(job_id: str, query: str):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(_process_query(job_id, query))
