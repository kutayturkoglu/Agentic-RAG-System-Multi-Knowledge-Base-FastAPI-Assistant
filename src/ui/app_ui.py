"""
Module: Gradio User Interface for FastAPI RAG Assistant
-------------------------------------------------------

This module defines a function `create_gradio_app()` that returns a ready-to-launch
Gradio demo instance. It can be launched standalone or from main.py.
"""

import gradio as gr
from src.agents.manager_agent import ManagerAgent 

agent = ManagerAgent()

# ---- Function to handle user queries ----
def ask_question(message, history):
    """
    Query the RAG system and return a markdown-formatted answer.
    """
    try:
        response = agent.run(message)
        if not response:
            return "No relevant results found."
        return response
    except Exception as e:
        return f"Error: {e}"

# ---- Custom CSS for ChatGPT-like style ----
custom_css = """
#chatbot {height: 650px !important;}
.message.user {background-color: #1E1E2E; color: #E0E0E0; border-radius: 10px; padding: 10px 14px;}
.message.bot {background-color: #2A2A3C; color: #F3F3F3; border-radius: 10px; padding: 10px 14px;}
footer {visibility: hidden;}
"""

# ---- Factory function to build Gradio app ----
def create_gradio_app():
    demo = gr.ChatInterface(
        fn=ask_question,
        title="⚡ FastAPI RAG Assistant",
        description=(
            "Ask me anything about **FastAPI documentation**.\n"
            "Powered by 🧠 LangChain + ⚙️ Groq + 🔍 FAISS vector search."
        ),
        theme="soft",
        css=custom_css,
        chatbot=gr.Chatbot(height=600, label="Chat History", bubble_full_width=False),
        textbox=gr.Textbox(
            label="Ask a question about FastAPI:",
            placeholder="e.g. Summarize and compare both Request and Response classes...",
            lines=2,
            scale=7,
            submit_btn=True,
            stop_btn=False
        ),
        examples=[
            ["How to configure CORS in FastAPI?"],
            ["Explain the difference between Request and Response classes."],
            ["How to deploy FastAPI on Docker?"],
        ],
    )
    return demo


# ---- Optional standalone run ----
if __name__ == "__main__":
    demo = create_gradio_app()
    demo.launch(server_name="0.0.0.0", server_port=7860)
