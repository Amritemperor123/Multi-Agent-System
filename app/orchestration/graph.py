from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from app.context.shared import SharedContext
from app.logging.config import logger
import operator

class AgentState(TypedDict):
    context: SharedContext

def orchestrator_node(state: AgentState):
    print("--- ORCHESTRATOR ---")
    context = state["context"]
    
    # 1. Check for Tool Failures (Assignment Requirement)
    if context.tool_results:
        last_tool = context.tool_results[-1]
        if not last_tool["accepted"]:
            status = last_tool["status"]
            if status == "timeout":
                logger.warn("Orchestrator: Handling tool timeout by falling back to synthesis", job_id=context.job_id)
                context.next_agent = "synthesis"
            elif status == "empty":
                logger.info("Orchestrator: Handling empty results by requesting critique", job_id=context.job_id)
                context.next_agent = "critique"
            elif status == "malformed":
                logger.error("Orchestrator: Malformed tool input detected. Terminating.", job_id=context.job_id)
                context.next_agent = "end"
            
            context.execution_trace.append({"agent_id": "orchestrator", "failure_handling": status, "decision": context.next_agent})
            return {"context": context}

    # 2. Standard Dynamic Routing
    if not context.task_graph:
        context.next_agent = "decomposition"
    else:
        # Check which tasks are completed
        completed_tasks = [t["agent_id"] for t in context.execution_trace]
        tasks = context.task_graph.get("tasks", [])
        
        # Simple task graph logic: find the first uncompleted task whose dependencies are met
        next_task = None
        for task in tasks:
            task_id = task.get("id")
            if task_id not in completed_tasks:
                dependencies = task.get("depends_on", [])
                if all(dep in completed_tasks for dep in dependencies):
                    next_task = task
                    break
        
        if next_task:
            context.next_agent = next_task.get("type")
        elif "synthesis" not in completed_tasks:
            context.next_agent = "synthesis"
        else:
            context.next_agent = "end"
    
    logger.info("Orchestrator decision", next_agent=context.next_agent, job_id=context.job_id)
    context.execution_trace.append({"agent_id": "orchestrator", "decision": context.next_agent})
    return {"context": context}

from app.agents.factory import DecompositionAgent, RetrievalAgent, CritiqueAgent, SynthesisAgent

async def decomposition_node(state: AgentState):
    print("--- DECOMPOSITION ---")
    context = state["context"]
    agent = DecompositionAgent()
    await agent.run(context)
    context.execution_trace.append({"agent_id": "decomposition", "output": context.task_graph})
    return {"context": context}

async def retrieval_node(state: AgentState):
    print("--- RETRIEVAL ---")
    context = state["context"]
    agent = RetrievalAgent()
    await agent.run(context)
    context.execution_trace.append({"agent_id": "retrieval", "output": context.retrieved_chunks})
    return {"context": context}

async def critique_node(state: AgentState):
    print("--- CRITIQUE ---")
    context = state["context"]
    agent = CritiqueAgent()
    await agent.run(context)
    context.execution_trace.append({"agent_id": "critique", "output": context.critique_results})
    return {"context": context}

async def synthesis_node(state: AgentState):
    print("--- SYNTHESIS ---")
    context = state["context"]
    agent = SynthesisAgent()
    await agent.run(context)
    context.execution_trace.append({"agent_id": "synthesis", "output": context.final_answer})
    return {"context": context}

def router(state: AgentState):
    next_agent = state["context"].next_agent
    if next_agent == "decomposition":
        return "decomposition"
    elif next_agent == "retrieval":
        return "retrieval"
    elif next_agent == "critique":
        return "critique"
    elif next_agent == "synthesis":
        return "synthesis"
    else:
        return END

workflow = StateGraph(AgentState)

workflow.add_node("orchestrator", orchestrator_node)
workflow.add_node("decomposition", decomposition_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("critique", critique_node)
workflow.add_node("synthesis", synthesis_node)

workflow.set_entry_point("orchestrator")

workflow.add_conditional_edges(
    "orchestrator",
    router,
    {
        "decomposition": "decomposition",
        "retrieval": "retrieval",
        "critique": "critique",
        "synthesis": "synthesis",
        END: END
    }
)

workflow.add_edge("decomposition", "orchestrator")
workflow.add_edge("retrieval", "orchestrator")
workflow.add_edge("critique", "orchestrator")
workflow.add_edge("synthesis", "orchestrator")

app_graph = workflow.compile()
