import asyncio
from app.database.session import AsyncSessionLocal
from app.database.models import Evaluation, PromptVersion
import uuid
import datetime

async def seed():
    async with AsyncSessionLocal() as session:
        # Seed initial prompts
        agents = ["decomposition", "retrieval", "critique", "synthesis"]
        for agent in agents:
            prompt = PromptVersion(
                agent_id=agent,
                prompt_text=f"Default prompt for {agent}",
                version=1,
                is_active=True
            )
            session.add(prompt)
        
        await session.commit()
        print("Database seeded with initial prompts.")

if __name__ == "__main__":
    asyncio.run(seed())
