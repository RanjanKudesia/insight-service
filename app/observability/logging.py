"""structlog JSON logging config and the request context middleware.

The middleware owns the cross-cutting per-request concerns: request_id, the
wall-clock timeout budget (504 + failed-job persistence on breach), Prometheus
request metrics, the structlog context, and the X-Trace-Id response header.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.observability import metrics
from app.observability.tracing import current_trace_id_hex, stamp_request_id

REQUEST_ID_HEADER = "X-Request-Id"
TRACE_ID_HEADER = "X-Trace-Id"

# structlog contextvars are bound per-request so every log line within a
# request automatically carries request_id / consumer_id / path.


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog to emit JSON to stdout."""
    logging.basicConfig(format="%(message)s", level=getattr(logging, level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "insight") -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


def _endpoint_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path or request.url.path


class RequestContextMiddleware(BaseHTTPMiddleware):
    """request_id + timeout budget + metrics + trace header, all per request."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        request.state.request_id = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            path=request.url.path,
            method=request.method,
        )
        # Stamp request_id onto the active (server) span; child spans created by
        # the agent carry it explicitly via their own attributes.
        stamp_request_id(request_id)
        log = get_logger()
        settings = request.app.state.settings
        budget = getattr(settings, "request_timeout_seconds", 120.0)
        start = time.perf_counter()
        try:
            response = await asyncio.wait_for(call_next(request), budget)
        except TimeoutError:
            response = await self._on_timeout(request, request_id, start, log)
        except Exception:
            latency_ms = (time.perf_counter() - start) * 1000
            log.error("request_failed", latency_ms=round(latency_ms, 2))
            self._record(request, 500, start)
            raise

        latency_ms = (time.perf_counter() - start) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        trace_id = current_trace_id_hex()
        if trace_id:
            response.headers[TRACE_ID_HEADER] = trace_id
        self._record(request, response.status_code, start)
        log.info(
            "request_completed",
            status_code=response.status_code,
            latency_ms=round(latency_ms, 2),
        )
        return response

    async def _on_timeout(
        self, request: Request, request_id: str, start: float, log: structlog.stdlib.BoundLogger
    ) -> Response:
        """Persist a failed job (partial -> failed-job semantics) and return 504."""
        latency_ms = (time.perf_counter() - start) * 1000
        job_id: str | None = None
        jobs = getattr(request.app.state, "jobs", None)
        if jobs is not None:
            try:
                job_id = await jobs.create("timeout")
                await jobs.mark_failed(job_id, "request timeout budget exceeded")
            except Exception:
                job_id = None
        log.error("request_timeout", latency_ms=round(latency_ms, 2))
        body: dict[str, object] = {
            "detail": "Request exceeded the timeout budget",
            "request_id": request_id,
        }
        if job_id:
            body["job_id"] = job_id
        return JSONResponse(status_code=504, content=body)

    @staticmethod
    def _record(request: Request, status_code: int, start: float) -> None:
        consumer = getattr(request.state, "consumer_id", "anonymous")
        metrics.record_request(
            endpoint=_endpoint_label(request),
            method=request.method,
            status_code=status_code,
            consumer=consumer,
            latency_seconds=time.perf_counter() - start,
        )
