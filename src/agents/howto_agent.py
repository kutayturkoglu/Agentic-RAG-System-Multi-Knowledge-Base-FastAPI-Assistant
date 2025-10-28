from src.agents.baseretriever_agent import BaseRetrieverAgent
from src.config.settings import INDEX_DIR
import os

class HowToAgent(BaseRetrieverAgent):
    def __init__(self):
        super().__init__(
            name="howto",
            index_path=os.path.join(INDEX_DIR, "howto"),
            llm_model="llama-3.1-8b-instant"
        )
