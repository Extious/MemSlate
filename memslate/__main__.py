"""CLI entrypoint for starting MemSlate, running Docker healthchecks, or pre-warming ONNX weights."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.server import create_http_server


def run_healthcheck(cfg: MemSlateConfig) -> int:
    probe_host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
    scheme = "http"
    url = f"{scheme}://{probe_host}:{cfg.port}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            if resp.status != 200:
                return 1
            body = json.loads(resp.read().decode("utf-8"))
            return 0 if body.get("status") == "ok" else 1
    except Exception:
        return 1


def preload_onnx_models(cache_dir: str, embedding_model: str, include_reranker: bool, rerank_model: str) -> int:
    target = Path(cache_dir)
    target.mkdir(parents=True, exist_ok=True)
    print(f"Pre-warming ONNX embedding model '{embedding_model}' into {target} ...", flush=True)
    from fastembed import TextEmbedding  # type: ignore[import-untyped]

    emb = TextEmbedding(model_name=embedding_model, cache_dir=str(target))
    _ = list(emb.embed(["warmup probe"]))
    print(f"Cached embedding model '{embedding_model}' OK.", flush=True)

    if include_reranker:
        print(f"Pre-warming ONNX Cross-Encoder reranker '{rerank_model}' into {target} ...", flush=True)
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore[import-untyped]

        enc = TextCrossEncoder(model_name=rerank_model, cache_dir=str(target))
        _ = list(enc.rerank("warmup", ["warmup document"]))
        print(f"Cached reranker model '{rerank_model}' OK.", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = MemSlateConfig.from_env()
    parser = argparse.ArgumentParser(
        prog="memslate",
        description="MemSlate — Production open-source AI memory & context engine (Supermemory v5 compatible)",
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
    parser.add_argument(
        "--healthcheck",
        action="store_true",
        help="Probe local /health endpoint and exit 0 if healthy (used by Docker HEALTHCHECK)",
    )
    parser.add_argument(
        "--preload-models",
        action="store_true",
        help="Download and cache local ONNX models into --cache-dir during Docker image build",
    )
    parser.add_argument(
        "--include-reranker",
        action="store_true",
        help="Also pre-warm the ONNX Cross-Encoder reranker when --preload-models is set",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(cfg.resolved_model_cache_dir()),
        help="Target directory for --preload-models",
    )
    parser.add_argument("--version", action="version", version=f"memslate {__version__}")

    args = parser.parse_args(argv)
    cfg.host = args.host
    cfg.port = args.port
    cfg.db_path = Path(args.db)

    if args.healthcheck:
        return run_healthcheck(cfg)

    if args.preload_models:
        return preload_onnx_models(
            cache_dir=args.cache_dir,
            embedding_model=cfg.embedding_model,
            include_reranker=args.include_reranker,
            rerank_model=cfg.rerank_model,
        )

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

    print(
        f"MemSlate v{__version__} listening on {cfg.host}:{cfg.port} "
        f"(runtime={'uvicorn+fastapi' if use_uvicorn else 'stdlib'})",
        flush=True,
    )
    print(
        f"Storage: {cfg.resolved_db_path()} | Vector: {cfg.vector_backend} | "
        f"Embeddings: {cfg.embedding_provider} | Worker: {cfg.enable_worker}",
        flush=True,
    )

    if use_uvicorn:
        import uvicorn

        from memslate.fastapi_app import create_fastapi_app

        app = create_fastapi_app(cfg)
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info", timeout_graceful_shutdown=15)
        return 0

    httpd = create_http_server(cfg)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MemSlate...", flush=True)
    finally:
        httpd.server_close()
        httpd.engine.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
