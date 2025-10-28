"""
Main entry point for the FastAPI RAG system.
You can run both backend and Gradio UI here.
"""

from multiprocessing import Process
from src.ui.app_ui import create_gradio_app
import multiprocessing

def run_gradio():
    """Run the Gradio chat UI."""
    demo = create_gradio_app()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    p = Process(target=run_gradio)
    p.start()

