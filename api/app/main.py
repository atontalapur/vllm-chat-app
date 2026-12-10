"""FastAPI application layer.

Sits between the chat UI and the model server. It adds nothing the model server
cannot do on its own — that is the point: this is where authentication, request
validation, logging, and error shaping live in a real system, and keeping it in
the path means those concerns are always exercised.

Route auth is deliberately per-route, not global:

    /chat/stream   X-API-Key required
    /feedback      X-API-Key required, rate limited per key
    /health        open — the Compose healthcheck has no key
    /metrics       open — Prometheus has no key
"""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.active_model import ActiveModel
from app.auth import RequireApiKey
from app.config import settings
from app.logging import logger
from app.loop_metrics import LoopMetrics
from app.metrics import ACTIVE_MODEL_FALLBACKS, FEEDBACK, FEEDBACK_RATE_LIMITED
from app.ratelimit import RateLimiter
from app.schemas import ChatRequest, ErrorBody, FeedbackAccepted, FeedbackRequest
from app.trace_store import TraceStore
from app.tracing import FailureSignal, StreamAccumulator
from app.vllm_client import ModelNotServed, UpstreamError, stream_chat

# Module-level so tests can substitute it. start() decides whether it does
# anything; with no DSN configured it stays disabled and submit() is a no-op.
trace_store = TraceStore(
    dsn=settings.trace_db_url,
    queue_size=settings.trace_queue_size,
    write_timeout_s=settings.trace_write_timeout_s,
)

# Which model name goes upstream: the base model or a promoted adapter. Reads
# the registry in the background with the same role and DSN as the trace
# store, and never on the request path.
active_model = ActiveModel(
    dsn=settings.trace_db_url,
    base_model=settings.model_id,
    refresh_s=settings.active_adapter_refresh_s,
    timeout_s=settings.trace_write_timeout_s,
)

# The loop's gauges, from the same registry on a slower timer.
loop_metrics = LoopMetrics(
    dsn=settings.trace_db_url,
    refresh_s=settings.loop_metrics_refresh_s,
    timeout_s=settings.trace_write_timeout_s,
)

# Module-level for the same reason as the store: tests swap it for one with a
# controllable clock.
feedback_limiter = RateLimiter(
    rate_per_s=settings.feedback_rate_per_s, burst=settings.feedback_burst
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the trace store's background worker for the life of the process.

    start() never raises: a trace store that will not open must not stop the
    api from serving chat.
    """
    await trace_store.start()
    await active_model.start()
    await loop_metrics.start()
    try:
        yield
    finally:
        await loop_metrics.aclose()
        await active_model.aclose()
        await trace_store.aclose()


app = FastAPI(
    title="vllm-chat-app API",
    description="Application layer between the chat UI and the model server.",
    version="0.1.0",
    lifespan=lifespan,
)

# Exposes /metrics. Left unauthenticated on purpose — see the module docstring.
Instrumentator().instrument(app).expose(app, include_in_schema=True)


@app.middleware("http")
async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
    """One structured line per request, on stdout.

    request_id is generated here and echoed on the response so a user reporting
    a problem can name the exact request in the logs.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()

    response = await call_next(request)

    # Health and metrics are polled every few seconds; logging them would bury
    # the actual traffic.
    if request.url.path not in ("/health", "/metrics"):
        logger.info(
            "request",
            extra={
                "context": {
                    "request_id": request_id,
                    "path": request.url.path,
                    "method": request.method,
                    "status": response.status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            },
        )

    response.headers["X-Request-ID"] = request_id
    return response


def _signal(request_id: str, kind: str, detail: str | None = None) -> None:
    """Record a failure signal. Never raises.

    Called from error handlers and from inside the response body generator,
    where an exception would turn bookkeeping into a second failure on top of
    the one being recorded.
    """
    try:
        trace_store.submit_signal(FailureSignal(request_id, kind, detail))
    except Exception as exc:  # noqa: BLE001 - signals may never break a response
        logger.error(
            "failure signal submission failed",
            extra={"context": {"request_id": request_id, "kind": kind, "error": str(exc)}},
        )


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Liveness only.

    Deliberately does not probe the model server. Startup ordering is Compose's
    job (`depends_on: condition: service_healthy`); conflating the two would
    make this service report unhealthy — and get restarted — every time the
    model server hiccuped.
    """
    return {"status": "ok"}


@app.post(
    "/chat/stream",
    dependencies=[RequireApiKey],
    responses={
        401: {"model": ErrorBody, "description": "Missing or invalid API key"},
        413: {"model": ErrorBody, "description": "Conversation too large"},
        502: {"model": ErrorBody, "description": "Model server unreachable or failing"},
    },
    tags=["chat"],
)
async def chat_stream(req: ChatRequest, request: Request) -> Response:
    """Proxy a chat completion, streaming tokens back as server-sent events."""
    request_id: str = request.state.request_id

    # Bound the conversation before it reaches the model. Without this, a long
    # session grows the prompt until it overruns the context window and the
    # model server returns a hard error mid-conversation.
    total_chars = sum(len(m.content) for m in req.messages)
    if total_chars > settings.max_total_chars:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content=ErrorBody(
                error="conversation_too_large",
                detail=(
                    f"conversation is {total_chars} characters, limit is "
                    f"{settings.max_total_chars}. Start a new chat."
                ),
                request_id=request_id,
            ).model_dump(),
        )

    # Read once, so the trace records the model that actually answered even
    # if a promotion lands while this response is streaming.
    model = active_model.current()
    accumulator = StreamAccumulator()
    stream = stream_chat(req, request_id, accumulator=accumulator, model=model)

    # Pull the first chunk before returning, so a connection failure becomes a
    # real 502 instead of a 200 whose body immediately errors. Once the
    # response starts, the status code can no longer be changed.
    try:
        try:
            first = await anext(stream)
        except ModelNotServed:
            if model == settings.model_id:
                raise
            # The registry names an adapter vLLM does not have, which is the
            # state after a vLLM restart until `make serving` reloads it. The
            # base model answers instead: a worse answer beats an error.
            logger.error(
                "promoted adapter is not loaded upstream, answering with the base model",
                extra={"context": {"request_id": request_id, "adapter": model}},
            )
            ACTIVE_MODEL_FALLBACKS.inc()
            model = settings.model_id
            accumulator = StreamAccumulator()
            stream = stream_chat(req, request_id, accumulator=accumulator, model=model)
            first = await anext(stream)
    except UpstreamError as exc:
        logger.error(
            "upstream unavailable",
            extra={"context": {"request_id": request_id, "detail": exc.detail}},
        )
        _signal(request_id, "upstream_error", exc.detail)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorBody(
                error="upstream_error", detail=exc.detail, request_id=request_id
            ).model_dump(),
        )
    except StopAsyncIteration:
        _signal(request_id, "upstream_error", "model server produced no output")
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorBody(
                error="upstream_error",
                detail="model server produced no output",
                request_id=request_id,
            ).model_dump(),
        )

    async def body() -> AsyncIterator[str]:
        yield first
        async for chunk in stream:
            yield chunk

        # Only after the last chunk has gone out. submit() returns immediately
        # and is documented never to raise.
        #
        # Belt and braces all the same: this code runs *inside* the response
        # body generator, so anything escaping here would abort a response the
        # user has already received in full — turning a bookkeeping bug into a
        # visibly broken chat. The guarantee is worth making structural instead
        # of trusting a docstring two modules away.
        #
        # Reached only on a clean end of stream. If the client disconnects
        # early this generator is closed instead, and the partial trace is
        # discarded rather than written: a response the user never saw, with no
        # finish_reason, is not a training example.
        try:
            trace_store.submit(
                accumulator.build(
                    request_id=request_id,
                    model=model,
                    messages=[m.model_dump() for m in req.messages],
                )
            )
        except Exception as exc:  # noqa: BLE001 - tracing may never break a response
            logger.error(
                "trace submission failed",
                extra={"context": {"request_id": request_id, "error": str(exc)}},
            )

        # The trace above is still written in both cases: it holds the prompt,
        # and curation needs the prompt to decide what the signal is worth.
        if accumulator.interrupted:
            _signal(
                request_id,
                "stream_interrupted",
                f"connection lost after {accumulator.chunks_observed} chunks",
            )
        elif accumulator.finish_reason == "length":
            _signal(request_id, "truncated", f"max_tokens={req.max_tokens}")

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Request-ID": request_id,
            # Without this an intermediary proxy may buffer the whole response
            # and defeat streaming.
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/feedback",
    dependencies=[RequireApiKey],
    status_code=status.HTTP_202_ACCEPTED,
    response_model=FeedbackAccepted,
    responses={
        401: {"model": ErrorBody, "description": "Missing or invalid API key"},
        429: {"model": ErrorBody, "description": "Too many ratings for this key"},
    },
    tags=["chat"],
)
async def feedback(
    req: FeedbackRequest,
    request: Request,
    x_api_key: Annotated[str, Header()],
) -> Response:
    """Rate one answer. A thumbs-down becomes a failure signal for curation.

    202, not 200: the row is queued for the trace writer and may still be
    dropped if the store is down, the same trade every other write here makes.

    The `request_id` is not checked against `traces`. The api's database role
    cannot read that table, on purpose, so a rating for an unknown or dropped
    trace is stored and curation discards it at the join.

    A thumbs-up is counted and not stored. `failure_signals` holds reasons to
    doubt an answer, and the absence of a row already means there are none.
    """
    # RequireApiKey has already run, so the header is present and valid. The
    # limiter runs after auth so a caller with no key cannot spend the budget
    # of the one that has it.
    wait_s = feedback_limiter.check(x_api_key)
    if wait_s > 0:
        FEEDBACK_RATE_LIMITED.inc()
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": RateLimiter.retry_after_header(wait_s)},
            content=ErrorBody(
                error="rate_limited",
                detail="too many ratings, slow down",
                request_id=request.state.request_id,
            ).model_dump(),
        )

    FEEDBACK.labels(rating=req.rating).inc()
    if req.rating == "down":
        _signal(str(req.request_id), "thumbs_down")
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED, content=FeedbackAccepted().model_dump()
    )
