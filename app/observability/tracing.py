"""OpenTelemetry tracing — vendor-neutral, OTLP only (no LangSmith).

Configured via `OTEL_EXPORTER_OTLP_ENDPOINT`. When unset, no exporter is
installed and every span is a cheap no-op against the default tracer, so the
manual spans sprinkled through the agent cost effectively nothing in dev/tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.trace import Span

if TYPE_CHECKING:
    from fastapi import FastAPI

    from app.core.config import Settings

_TRACER_NAME = "insight-service"
_configured = False


def configure_tracing(settings: Settings, app: FastAPI) -> None:
    """Install an OTLP exporter + FastAPI instrumentation when an endpoint is
    configured; otherwise leave the default no-op tracer in place."""
    global _configured
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    endpoint = settings.otel_exporter_otlp_endpoint.strip()
    if endpoint and not _configured:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(
            resource=Resource.create(
                {"service.name": settings.otel_service_name})
        )
        provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _configured = True

    # Auto-instrument FastAPI regardless — it's a no-op span source when the
    # provider is the default (unconfigured) one.
    try:
        FastAPIInstrumentor.instrument_app(app)
    except Exception:
        pass


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME)


def set_span_attrs(span: Span, attrs: dict[str, Any]) -> None:
    for key, value in attrs.items():
        if value is not None:
            span.set_attribute(key, value)


def current_trace_id_hex() -> str | None:
    """Hex trace id of the active span, or None when there is no real trace."""
    ctx = trace.get_current_span().get_span_context()
    if not ctx or not ctx.trace_id:
        return None
    return format(ctx.trace_id, "032x")


def stamp_request_id(request_id: str) -> None:
    """Attach the request_id to the active span (no-op without a real trace)."""
    span = trace.get_current_span()
    if span.get_span_context().trace_id:
        span.set_attribute("request_id", request_id)
