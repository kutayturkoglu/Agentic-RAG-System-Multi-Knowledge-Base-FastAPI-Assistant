# Agentic RAG System – Multi-Knowledge-Base FastAPI Assistant

This project implements a **multi-agent Retrieval-Augmented Generation (RAG)** system that can:
- Retrieve answers from multiple FAISS-indexed knowledge bases (e.g., FastAPI docs)
- Route queries intelligently across specialized agents
- Handle out-of-scope or external questions via a **web search agent**
- Provide a **ChatGPT-style Gradio UI**

---

## 🚀 System Overview

![Multiagent RAG Pipeline](./assets/multimodal_agent.png.png)

Each agent has its own FAISS index trained on a specific section of the FastAPI documentation.  
When a user sends a query, the **Router LLM (Llama-3.1-8B-instant via Groq)** decides which agent should handle it.  
If the query is unrelated to FastAPI, it’s passed to the **WebSearchAgent**, which searches the web and summarizes results.

---

## Features

* Multi-knowledge-base retrieval  
* Automatic query routing (LLM-based)  
* Groq API for fast inference  
* HuggingFace embeddings (`all-MiniLM-L6-v2`)  
* FAISS for semantic vector search  
* Optional web search (DuckDuckGo + DDGS)  
* Gradio chat UI (ChatGPT-style)  
* Docker-ready + `.env` support  

---

## UI
A screenshot of the index of the UI:
![UI Index](./assets/UI_index.png)

Question: How to deploy FastAPI on Docker?
![Deployment](./assets/deployment.png)

Now to test some edge cases.

Question: Who is Thomas Edison?
![Web](./assets/web.png)

As it can be seen that the model is able to understand an OOD question, and direct it to the web.

## 📂 Project Structure

```bash
rag-agent/
│
├── src/
│ ├── agents/
│ │ ├── base_retriever_agent.py # Generic retriever
│ │ ├── manager_agent.py # Orchestrates all agents
│ │ ├── main_agent.py # FastAPI overview section
│ │ ├── tutorial_agent.py # Tutorial section
│ │ ├── reference_agent.py # Reference/API section
│ │ ├── howto_agent.py # How-to guides
│ │ ├── deployment_agent.py # Deployment & production
│ │ ├── advanced_agent.py # Async, security, middleware, etc.
│ │ └── web_agent.py # Web search agent
│ │
│ ├── pipelines/
│ │ ├── scrape_and_save.py # Scrapes FastAPI docs
│ │ ├── summarize.py # Summarizes text chunks
│ │ └── embed_and_index.py # Embeds text + builds FAISS index
│ │
│ ├── ui/
│ │ └── app_ui.py # Gradio chat interface
│ │
│ ├── config/
│ │ └── settings.py # Environment & constants
│ │
│ └── main.py # Entry point (starts Gradio UI)
│
├── data/ # FAISS indexes
├── requirements.txt
├── environment.yml
├── Dockerfile
├── rebuild.sh
├── .env
├── .dockerignore
└── README.md
```


---

## ⚙️ Installation

### 🧩 Option 1: Local environment (Conda)

```bash
conda env create -f environment.yml
conda activate agentic_rag
```
Create a .env file:

```bash
GROQ_API_KEY=your_groq_api_key_here
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=700
CHUNK_OVERLAP=0
INDEX_DIR=data/fatapi_faiss_index
```

Then install: 

```bash
pip install -r requirements.txt
```
### 🐳 Option 2: Docker (recommended)

Make sure Docker is running, then:
```bash
bash rebuild.sh
```

This will:
1) Stop and remove old containers
2) Build a fresh Docker image (rag-multiui)
3) Run it with .env variables and data volume mounted

After building, check logs:
```bash
docker logs -f rag-container
```

You should see:
```bash
Running on http://0.0.0.0:7860
```

## 🧱 Building the FAISS Index
If you don’t already have FAISS indexes, run locally:
```bash
python -m src.pipelines.scrape_and_save
```
This will:
1) Scrape all URLs from your ```.env``` file's ```URL_GROUPS```
2) Summarize each page
3) Build FAISS indexes for each section under ```data/fatapi_faiss_index/```

Example folder:
```bash
data/fatapi_faiss_index/
├── main/
│   ├── index.faiss
│   └── index.pkl
├── tutorial/
├── reference/
└── ...
```
## 🧠 Running the App
#### Locally:
```bash
python main.py
```

#### Dokcer:
```bash
docker start rag-container
```

Then open in your browser:
👉 http://localhost:7860

## 💬 Example Queries

| User Query                         | Routed Agent      | Description                       |
| ---------------------------------- | ----------------- | --------------------------------- |
| “How to configure CORS?”           | `HowToAgent`      | Fetches setup instructions        |
| “Explain RequestValidationError.”  | `ReferenceAgent`  | Retrieves API class reference     |
| “Deploy FastAPI on Docker.”        | `DeploymentAgent` | Shows production deployment guide |
| “What are FastAPI’s key features?” | `MainAgent`       | Summarizes overview section       |
| “Who maintains FastAPI?”           | `MainAgent`       | Fetches community/people info     |
| “What’s new in FastAPI 2025?”      | `WebSearchAgent`  | Uses live web search              |

## 🎨 Gradio UI
* ChatGPT-style chat with markdown answers
* Automatic routing & summarization
* Custom dark theme
* Persistent history within session

Launch UI:

```bash
python main.py
```
or inside Docker:
```bash
docker run -p 7860:7860 rag-multiui
```
## 📊 Optional: MLflow Integration (next step)
One can add experiment tracking to log:
* Which agent handled which query
* Response latency
* Embedding / FAISS metrics
* Summarization quality

Coming soon! ```src/tracking/mlflow_logger.py```

## 🧩 Tech Stack
| Layer                              | Tool                               |
| ---------------------------------- | ---------------------------------- |
| **Core LLM**                       | Groq – Llama-3.1-8B-Instant        |
| **Retrieval**                      | FAISS                              |
| **Embeddings**                     | HuggingFace – SentenceTransformers |
| **Router LLM**                     | LangChain + Groq                   |
| **UI**                             | Gradio                             |
| **Web Search**                     | SmolAgents + DDGS (DuckDuckGo)     |
| **Containerization**               | Docker                             |
| **Experiment Tracking (optional)** | MLflow                             |

## 🛠️ Troubleshooting
| Issue                                      | Fix                                                                   |
| ------------------------------------------ | --------------------------------------------------------------------- |
| `RuntimeError: could not open index.faiss` | Make sure `data/` is mounted into Docker (`-v $(pwd)/data:/app/data`) |
| `ImportError: ddgs not found`              | Add `ddgs==9.6.1` to requirements.txt                                 |
| `CUDA re-initialize error`                 | Use Python `spawn` start method or run entirely in one process        |
| `Router always picks main`                 | Check router LLM temperature (set to 0.3–0.5 for variety)             |


## 🌟 Acknowledgements

This project builds upon the work and open-source contributions of the following ecosystems:

- [**FastAPI**](https://fastapi.tiangolo.com) — Modern, high-performance web framework for building APIs with Python 3.7+.
- [**LangChain**](https://www.langchain.com) — Framework for developing applications powered by language models.
- [**Groq**](https://groq.com) — Low-latency inference hardware and LLM API provider.
- [**SmolAgents**](https://github.com/huggingface/smolagents) — Lightweight framework for multi-agent reasoning and tool use.
- [**Hugging Face Sentence Transformers**](https://www.sbert.net) — Embedding models for semantic similarity and retrieval.
- [**FAISS**](https://faiss.ai) — Efficient similarity search and clustering library for dense vectors.
- [**Gradio**](https://www.gradio.app) — Open-source Python library for creating interactive web UIs for machine learning models.
- [**Hugging Face Cookbook: Multi-Agent RAG System**](https://huggingface.co/learn/cookbook/multiagent_rag_system) — Example and inspiration for building multi-knowledge-base retrieval pipelines.