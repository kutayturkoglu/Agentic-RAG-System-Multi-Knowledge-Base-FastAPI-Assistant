from src.agents.baseretriever_agent import BaseRetrieverAgent
from src.config.settings import INDEX_DIR
import os

class ReferenceAgent(BaseRetrieverAgent):
    def __init__(self):
        super().__init__(
            name="reference",
            index_path=os.path.join(INDEX_DIR, "reference"),
            llm_model="llama-3.1-8b-instant"
        )
