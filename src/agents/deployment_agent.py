from src.agents.baseretriever_agent import BaseRetrieverAgent
from src.config.settings import INDEX_DIR
import os

class DeploymentAgent(BaseRetrieverAgent):
    def __init__(self):
        super().__init__(
            name="deployment",
            index_path=os.path.join(INDEX_DIR, "deployment"),
            llm_model="llama-3.1-8b-instant"
        )
