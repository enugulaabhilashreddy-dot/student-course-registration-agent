"""FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.graph.state import CompiledStateGraph

from app.agent.graph import build_collection_graph
from app.api.routes import router
from app.observability.langfuse import close_langfuse, initialize_langfuse


def create_app(graph: CompiledStateGraph | None = None) -> FastAPI:
    """Create the API and retain one graph/checkpointer for its process lifetime.

    An injected graph supports isolated tests. Production startup builds one
    graph so its in-memory saver is shared across all requests handled here.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.observability = initialize_langfuse()
        application.state.graph = graph if graph is not None else build_collection_graph()
        try:
            yield
        finally:
            close_langfuse(application.state.observability)
            application.state.observability = None
            application.state.graph = None

    application = FastAPI(
        title="Student Course Registration Agent",
        description="Chat API for the student course registration workflow.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
