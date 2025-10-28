import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config.settings import INDEX_DIR, EMBEDDING_MODEL

# --- Setup logger ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # console
        logging.FileHandler("logs/inspect_index.log", mode="w")  # file
    ]
)
logger = logging.getLogger(__name__)

def print_section(section: str, max_chars=4000):
    """
    Prints or logs the contents of all documents that belong to a given section.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

    section = section.lower()
    logger.info(f"Listing documents for section: '{section}'")

    matches = [
        d for d in db.docstore._dict.values()
        if d.metadata.get("section", "").lower() == section
    ]

    logger.info(f"Found {len(matches)} documents in '{section}' section.")

    for i, d in enumerate(matches, 1):
        source = d.metadata.get("source", "unknown")
        logger.info(f"--- Document {i} ---")
        logger.info(f"Source: {source}")
        text = d.page_content[:max_chars].strip()
        logger.info(text + "\n")

if __name__ == "__main__":
    print_section("advanced")
