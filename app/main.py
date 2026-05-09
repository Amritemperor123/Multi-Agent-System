import os
import json
import uuid
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
from app.logging.config import setup_logging, logger
from app.database.session import engine, AsyncSessionLocal
from app.database.models import Base, Job, Trace, Evaluation, PromptVersion, PromptReview
from sqlalchemy import select
import redis.asyncio as redis

setup_logging()

app = FastAPI(title="Mega AI Multi-Agent System")

# Mount frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")

class QueryRequest(BaseModel):
    query: str

class PromptReviewRequest(BaseModel):
    prompt_id: str
    approved: bool

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

from app.worker import celery_app

@app.post("/query")
async def submit_query(request: QueryRequest):
    """
    Submit a query and receive a streaming SSE response with real-time agent activity.
    (Endpoint 1 of 5)
    """
    job_id = str(uuid.uuid4())
    
    async with AsyncSessionLocal() as session:
        job = Job(id=job_id, query=request.query, status="queued")
        session.add(job)
        await session.commit()

    # Dispatch to Celery
    celery_app.send_task("process_query", args=[job_id, request.query])
    
    async def event_generator():
        redis_client = redis.from_url(REDIS_URL)
        pubsub = redis_client.pubsub()
        await pubsub.subscribe(f"events_{job_id}")
        
        # Initial event with job_id
        yield f"data: {json.dumps({'job_id': job_id, 'event': 'queued'})}\n\n"
        
        try:
            while True:
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=60)
                if message:
                    data = message['data'].decode('utf-8')
                    yield f"data: {data}\n\n"
                    
                    # Stop streaming if job is completed or errored
                    event_data = json.loads(data)
                    if event_data.get("event") in ["completed", "error"]:
                        break
                await asyncio.sleep(0.01)
        finally:
            await pubsub.unsubscribe(f"events_{job_id}")
            await redis_client.close()

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.on_event("startup")
async def startup():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created")

@app.get("/trace/{job_id}")
async def get_trace(job_id: str):
    """
    Retrieve the full execution trace for a completed job by job ID.
    (Endpoint 2 of 5)
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Trace).where(Trace.job_id == job_id))
        traces = result.scalars().all()
        return {"job_id": job_id, "trace": [t.__dict__ for t in traces]}

@app.get("/eval/latest")
async def get_latest_eval():
    """
    Retrieve the latest eval run summary broken down by test category and scoring dimension.
    (Endpoint 3 of 5)
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Evaluation).order_by(Evaluation.timestamp.desc()).limit(15))
        evals = result.scalars().all()
        return {"summary": [e.__dict__ for e in evals]}

from app.evaluation.harness import EvaluationHarness
from app.prompts.optimizer import PromptOptimizer

@app.post("/prompt/review")
async def review_prompt(request: PromptReviewRequest):
    """
    Submit a human approval or rejection for a pending prompt rewrite.
    (Endpoint 4 of 5)
    """
    async with AsyncSessionLocal() as session:
        prompt_v = await session.get(PromptVersion, int(request.prompt_id))
        if not prompt_v:
            raise HTTPException(status_code=404, detail="Prompt version not found")
        
        review = PromptReview(
            prompt_version_id=prompt_v.id,
            approved=request.approved
        )
        session.add(review)
        
        if request.approved:
            prompt_v.is_active = True
            
        await session.commit()
    return {"status": "success", "approved": request.approved}

@app.post("/eval/rerun")
async def rerun_eval():
    """
    Trigger a targeted re-eval on previously failed cases using the latest approved prompts.
    (Endpoint 5 of 5)
    """
    harness = EvaluationHarness()
    async with AsyncSessionLocal() as session:
        results = await harness.run_eval()
        for res in results:
            eval_entry = Evaluation(
                test_case_id=res.test_case_id,
                job_id=res.job_id,
                category=next(c.category for c in harness.test_cases if c.id == res.test_case_id),
                scores=res.scores,
                raw_output=res.raw_output,
                full_context=res.full_context
            )
            session.add(eval_entry)
        await session.commit()
    
    failures = [res for res in results if any(s["score"] < 0.7 for s in res.scores.values())]
    if failures:
        optimizer = PromptOptimizer()
        optimization = await optimizer.analyze_failures(results)
        
        async with AsyncSessionLocal() as session:
            new_version = PromptVersion(
                agent_id=optimization["agent_id"],
                prompt_text=optimization["new_prompt"],
                version=1,
                is_active=False
            )
            session.add(new_version)
            await session.commit()
            
    return {"status": "rerun_complete", "count": len(results), "optimizations_proposed": len(failures) > 0}
