"""CLI entrypoint for starting the MemSlate server (`python -m memslate` or `memslate`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.server import create_http_server


def main(argv: list[str] | None = None) -> int:
    cfg = MemSlateConfig.from_env()
    parser = argparse.ArgumentParser(
        prog="memslate",
        description="MemSlate — Open-source AI memory & context engine (Supermemory v5 compatible)",
    )
    parser.add_argument("--host", default=cfg.host, help=f"Bind host (default: {cfg.host})")
    parser.add_argument("--port", type=int, default=cfg.port, help=f"Bind port (default: {cfg.port})")
    parser.add_argument("--db", default=str(cfg.resolved_db_path()), help="Path to SQLite database file")
    parser.add_argument(
        "--server",
        choices=["auto", "stdlib", "uvicorn"],
        default="auto",
        help="HTTP runtime ('auto' uses uvicorn+fastapi if installed, else built-in threaded server)",
    )
    parser.add_argument("--version", action="version", version=f"memslate {__version__}")

    args = parser.parse_args(argv)
    cfg.host = args.host
    cfg.port = args.port
    cfg.db_path = Path(args.db)

    use_uvicorn = False
    if args.server in ("auto", "uvicorn"):
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401

            use_uvicorn = True
        except ImportError:
            if args.server == "uvicorn":
                print(
                    "Error: fastapi/uvicorn not installed. Install via `pip install 'memslate[fastapi]'`.",
                    file=sys.stderr,
                )
                return 1

    print(f"MemSlate v{__version__} listening on http://{cfg.host}:{cfg.port}")
    print(f"Storage: {cfg.resolved_db_path()} | Embeddings: {cfg.embedding_provider} | Extractor: {cfg.llm_provider}")

    if use_uvicorn:
        import uvicorn

        from memslate.fastapi_app import create_fastapi_app

        app = create_fastapi_app(cfg)
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
        return 0

    httpd = create_http_server(cfg)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MemSlate...")
    finally:
        httpd.server_close()
        httpd.engine.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
