from typing import List, Dict, Any
from app.agents.factory import BaseAgent
from app.evaluation.harness import EvalResult
from app.context.shared import SharedContext
import os
import json

class PromptOptimizer(BaseAgent):
    def __init__(self, model_name: str = "qwen3-32b-instruct"):
        super().__init__("meta_optimizer", model_name)

    async def analyze_failures(self, eval_results: List[EvalResult]) -> Dict[str, Any]:
        """
        Analyze evaluation failures and propose prompt optimizations.
        """
        # Filter for real failures
        failures = [res for res in eval_results if any(s["score"] < 0.7 for s in res.scores.values())]
        if not failures:
            return None

        # Group failures by potentially problematic agents (simplified for now)
        # In a real system, we'd look at the trace to see which agent failed
        target_agent = "decomposition" # Defaulting for demonstration
        
        # Get current prompt (this should be dynamic in a real app)
        current_prompt = "Decompose the following query into typed sub-tasks with explicit dependency graphs."

        # Meta-analysis prompt
        meta_prompt = f"""You are a Meta-Optimization Agent. Your goal is to improve the performance of the {target_agent} agent.
        
        CURRENT PROMPT:
        "{current_prompt}"
        
        EVALUATION FAILURES:
        {json.dumps([f.dict() for f in failures], indent=2)}
        
        Analyze why the current prompt is failing for these cases. 
        Propose a NEW prompt that addresses these issues.
        Return your analysis in this JSON format:
        {{
            "agent_id": "{target_agent}",
            "analysis": "detailed reasoning",
            "new_prompt": "the complete new prompt text",
            "justification": "why this will work"
        }}
        """
        
        # We need a dummy context for the LLM call tracking
        context = SharedContext(job_id="meta-opt", user_query="meta-analysis")
        response = await self.call_llm(meta_prompt, context)
        
        try:
            import re
            match = re.search(r'(\{.*\})', response, re.DOTALL)
            if match:
                proposal = json.loads(match.group(1))
                proposal["old_prompt"] = current_prompt
                # Simple diff generation
                import difflib
                diff = difflib.unified_diff(
                    current_prompt.splitlines(),
                    proposal["new_prompt"].splitlines(),
                    lineterm=''
                )
                proposal["diff"] = '\n'.join(list(diff))
                return proposal
        except Exception:
            # Fallback if LLM fails to return valid JSON
            return {
                "agent_id": target_agent,
                "old_prompt": current_prompt,
                "new_prompt": current_prompt + "\n\nNote: Be very precise.",
                "justification": "Automated fallback optimization.",
                "diff": "+ Be very precise."
            }
        
        return None
