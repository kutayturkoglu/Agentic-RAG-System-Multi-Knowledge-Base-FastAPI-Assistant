from src.agents.baseretriever_agent import BaseRetrieverAgent
from src.config.settings import INDEX_DIR
import os

class AdvancedAgent(BaseRetrieverAgent):
    def __init__(self):
        super().__init__(
            name="advanced",
            index_path=os.path.join(INDEX_DIR, "advanced"),
            llm_model="llama-3.1-8b-instant"
        )
