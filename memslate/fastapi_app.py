"""Production FastAPI ASGI application with SSE MCP streaming, Memory Router SSE, and lifespan worker management."""

import asyncio
import queue
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional, Union

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine
from memslate.server import MemSlateRouter

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    FastAPI = Any  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    CORSMiddleware = Any  # type: ignore[assignment,misc]
    JSONResponse = Any  # type: ignore[assignment,misc]
    StreamingResponse = Any  # type: ignore[assignment,misc]
    HAS_FASTAPI = False


def create_fastapi_app(
    config: Optional[MemSlateConfig] = None,
    engine: Optional[MemSlateEngine] = None,
) -> Any:
    if not HAS_FASTAPI:  # pragma: no cover
        raise RuntimeError(
            "FastAPI is not installed. Install with `pip install 'memslate[fastapi]'`."
        )

    cfg = config or (engine.config if engine else MemSlateConfig.from_env())
    owns_engine = engine is None
    eng = engine or MemSlateEngine(cfg)
    router = MemSlateRouter(eng)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if cfg.enable_worker:
            eng.jobs.start()
        try:
            yield
        finally:
            if owns_engine:
                eng.close()

    app = FastAPI(
        title="MemSlate",
        description="Production open-source AI memory, bi-temporal entity graph & MCP engine",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )
    app.state.engine = eng

    @app.get("/mcp/sse")
    @app.get("/ns/{namespace}/mcp/sse")
    async def mcp_sse_stream(request: Request, namespace: str | None = None) -> StreamingResponse:
        req_sid = request.headers.get("mcp-session-id") or request.query_params.get("sessionId")
        sess = eng.mcp.create_or_get_session(req_sid, namespace=namespace)
        post_endpoint = f"/ns/{namespace}/mcp" if namespace else "/mcp"

        async def event_generator() -> AsyncIterator[str]:
            yield f"event: endpoint\ndata: {post_endpoint}?sessionId={sess.session_id}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.to_thread(sess.events.get, True, 0.5)
                except queue.Empty:
                    continue
                if msg is None:
                    break
                yield f"event: message\ndata: {msg}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Mcp-Session-Id": sess.session_id, "Cache-Control": "no-cache"},
        )

    @app.post("/router/{namespace}/v1/chat/completions")
    async def memory_router_completions(namespace: str, request: Request) -> Any:
        raw_body = await request.body()
        hdrs = dict(request.headers)
        body = await request.json()
        conv_id = hdrs.get("x-sm-conversation-id")

        if body.get("stream") is True:
            stream_iter = eng.router_proxy.stream_chat_completions(
                namespace, body, hdrs, conversation_id=conv_id
            )
            return StreamingResponse(stream_iter, media_type="text/event-stream")

        status, resp_payload, extra_hdrs = await asyncio.to_thread(
            router.dispatch_with_headers,
            "POST",
            request.url.path,
            hdrs,
            raw_body,
        )
        return JSONResponse(status_code=status, content=resp_payload, headers=extra_hdrs)

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def catch_all(request: Request, full_path: str) -> JSONResponse:
        raw_body = await request.body()
        raw_path = request.url.path
        if request.url.query:
            raw_path = f"{raw_path}?{request.url.query}"
        status, payload, extra_hdrs = await asyncio.to_thread(
            router.dispatch_with_headers,
            request.method,
            raw_path,
            dict(request.headers),
            raw_body,
        )
        return JSONResponse(status_code=status, content=payload, headers=extra_hdrs)

    return app
