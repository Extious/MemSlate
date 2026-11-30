"""Optional FastAPI / ASGI application factory for production Uvicorn deployments."""

from __future__ import annotations

from typing import Any

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine
from memslate.server import MemSlateRouter


def create_fastapi_app(
    config: MemSlateConfig | None = None,
    engine: MemSlateEngine | None = None,
) -> Any:
    """Create a FastAPI ASGI app delegating to MemSlateRouter (requires `pip install memslate[fastapi]`)."""
    try:
        from fastapi import FastAPI, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "FastAPI is not installed. Install with `pip install 'memslate[fastapi]'` "
            "or run the built-in server via `python -m memslate`."
        ) from exc

    cfg = config or (engine.config if engine else MemSlateConfig.from_env())
    eng = engine or MemSlateEngine(cfg)
    router = MemSlateRouter(eng)

    app = FastAPI(
        title="MemSlate",
        description="Clean-room open-source AI memory & context engine (Supermemory v5 API compatible)",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = eng

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def catch_all(request: Request, full_path: str) -> JSONResponse:
        raw_body = await request.body()
        raw_path = request.url.path
        if request.url.query:
            raw_path = f"{raw_path}?{request.url.query}"
        status, payload = router.dispatch(
            request.method,
            raw_path,
            dict(request.headers),
            raw_body,
        )
        return JSONResponse(status_code=status, content=payload)

    return app
