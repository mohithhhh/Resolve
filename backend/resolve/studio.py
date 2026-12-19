"""Graph entrypoint for LangGraph Studio (`langgraph dev`).

Studio supplies its own checkpointer, so the graph is compiled without one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolve.graph import build_graph  # noqa: E402
from resolve.llm import get_chat_model  # noqa: E402

graph = build_graph(get_chat_model())
