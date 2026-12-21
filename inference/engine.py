#!/usr/bin/env python3
"""OpenAI-compatible inference server for the alleged-re1n ET checkpoint."""
from __future__ import annotations

import os
import sys


def _set_visible_gpu_before_torch_import() -> None:
    if __name__ != "__main__":
        return
    for index, arg in enumerate(sys.argv[1:]):
        if arg.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = arg.split("=", 1)[1]
            return
        if arg == "--gpu" and index + 2 <= len(sys.argv) - 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[index + 2]
            return


_set_visible_gpu_before_torch_import()

import argparse
import codecs
import dataclasses
import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any, Iterator, Literal

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from tokenizer.chat_template import render_chat

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
SPECIAL_STOP_TOKENS = (
    "<|assistant_end|>",
    "<|user_start|>",
    "<|system_start|>",
    "<|endoftext|>",
)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    seed: int | None = None
    n: int = Field(default=1, ge=1)
    logit_bias: dict[str, float] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None

    # Common OpenAI-compatible extensions.
    top_k: int | None = Field(default=None, ge=0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    assistant_end_bias: float | None = None
    min_new_tokens: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class GenerationDefaults:
    max_tokens: int = 1024
    temperature: float = 0.5
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    assistant_end_bias: float = 5.0
    min_new_tokens: int = 0
    seed: int | None = None


@dataclass(frozen=True)
class GenerationParams:
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    assistant_end_bias: float
    min_new_tokens: int
    seed: int | None
    logit_bias: dict[int, float]
    stop: tuple[str, ...]


@dataclass(frozen=True)
class TextGenerationEvent:
    text: str = ""
    finish_reason: Literal["stop", "length"] | None = None
    completion_tokens: int = 0


@dataclass(frozen=True)
class ServerConfig:
    model_name: str
    context_length: int
    quality_tested_context: int = 4096
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
    api_key: str | None = None
    reject_unsupported_tools: bool = False
    use_kv_cache: bool = True


class RequestAuditLogger:
    """Append full request/response diagnostics as one JSON object per line.

    These logs intentionally contain prompts and generated text. Enabling them
    is explicit because Onyx conversations may contain private information.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)

    def write(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        with self._lock:
            fd = os.open(self.path, flags, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as output:
                output.write(line)


class OpenAIRequestError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.param = param
        self.code = code


def _error_payload(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def _sse(payload: dict[str, Any] | str) -> str:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n"


class Engine:
    def __init__(
        self,
        model,
        tokenizer,
        *,
        config: ServerConfig,
        defaults: GenerationDefaults,
        device: str | torch.device,
        request_logger: RequestAuditLogger | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.defaults = defaults
        self.device = torch.device(device)
        self.request_logger = request_logger
        self.vocab_size = int(tokenizer.get_vocab_size())
        self.pad_token_id = 0  # Preserve interact.py / LegacyGPT.generate behavior.
        self.assistant_end_id = tokenizer.encode_special("<|assistant_end|>")
        self.special_stop_ids = {
            tokenizer.encode_special(token) for token in SPECIAL_STOP_TOKENS
        }
        self._generation_lock = threading.Lock()
        self._kv_cache = (
            model.allocate_kv_cache(max_seq_len=config.context_length, device=device)
            if config.use_kv_cache and hasattr(model, "allocate_kv_cache")
            else None
        )

    def _messages_for_prompt(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        rendered_messages = [
            {"role": message.role, "content": message.content or ""}
            for message in messages
        ]
        if self.config.system_prompt and not any(
            message["role"] == "system" for message in rendered_messages
        ):
            rendered_messages.insert(
                0, {"role": "system", "content": self.config.system_prompt}
            )
        return rendered_messages

    def render_prompt(self, messages: list[ChatMessage]) -> tuple[str, list[int]]:
        try:
            prompt = render_chat(
                self._messages_for_prompt(messages),
                add_generation_prompt=True,
                include_bos=True,
            )
        except ValueError as exc:
            raise OpenAIRequestError(str(exc), param="messages") from exc
        token_ids = self.tokenizer.encode(prompt)
        if not token_ids:
            raise OpenAIRequestError("messages produced an empty prompt", param="messages")
        return prompt, token_ids

    def resolve_params(self, request: ChatCompletionRequest) -> GenerationParams:
        if request.n != 1:
            raise OpenAIRequestError("only n=1 is supported", param="n")
        if request.logprobs or request.top_logprobs is not None:
            raise OpenAIRequestError("logprobs are not supported", param="logprobs")
        if request.response_format not in (None, {"type": "text"}):
            raise OpenAIRequestError(
                "only text response_format is supported", param="response_format"
            )
        if (
            self.config.reject_unsupported_tools
            and request.tools
            and request.tool_choice not in ("none", {"type": "none"})
        ):
            raise OpenAIRequestError(
                "native OpenAI tool calls are not supported by this checkpoint; "
                "disable tools for this model",
                param="tools",
                code="unsupported_feature",
            )

        max_tokens = (
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else request.max_tokens
        )
        max_tokens = self.defaults.max_tokens if max_tokens is None else max_tokens

        stop: tuple[str, ...]
        if request.stop is None:
            stop = ()
        elif isinstance(request.stop, str):
            stop = (request.stop,)
        else:
            stop = tuple(request.stop)
        if any(value == "" for value in stop):
            raise OpenAIRequestError("stop strings must not be empty", param="stop")
        if len(stop) > 4:
            raise OpenAIRequestError("at most 4 stop strings are supported", param="stop")

        logit_bias: dict[int, float] = {}
        for raw_token_id, bias in (request.logit_bias or {}).items():
            try:
                token_id = int(raw_token_id)
            except (TypeError, ValueError) as exc:
                raise OpenAIRequestError(
                    f"invalid logit_bias token id {raw_token_id!r}", param="logit_bias"
                ) from exc
            if not 0 <= token_id < self.vocab_size:
                raise OpenAIRequestError(
                    f"logit_bias token id {token_id} is outside the tokenizer vocabulary",
                    param="logit_bias",
                )
            logit_bias[token_id] = float(bias)

        return GenerationParams(
            max_tokens=int(max_tokens),
            temperature=(
                self.defaults.temperature
                if request.temperature is None or request.temperature == 0.0
                else float(request.temperature)
            ),
            top_k=self.defaults.top_k if request.top_k is None else int(request.top_k),
            top_p=self.defaults.top_p if request.top_p is None else float(request.top_p),
            repetition_penalty=(
                self.defaults.repetition_penalty
                if request.repetition_penalty is None
                else float(request.repetition_penalty)
            ),
            assistant_end_bias=(
                self.defaults.assistant_end_bias
                if request.assistant_end_bias is None
                else float(request.assistant_end_bias)
            ),
            min_new_tokens=(
                self.defaults.min_new_tokens
                if request.min_new_tokens is None
                else int(request.min_new_tokens)
            ),
            seed=self.defaults.seed if request.seed is None else int(request.seed),
            logit_bias=logit_bias,
            stop=stop,
        )

    @staticmethod
    def _left_pad_to_multiple(
        tokens: torch.LongTensor, multiple: int, pad_token_id: int
    ) -> torch.LongTensor:
        pad_len = (-tokens.size(0)) % multiple
        if pad_len == 0:
            return tokens
        padding = torch.full(
            (pad_len,), pad_token_id, dtype=tokens.dtype, device=tokens.device
        )
        return torch.cat([padding, tokens])

    @staticmethod
    def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
        filtered = logits.clone()
        if top_k > 0:
            topk_values, _ = torch.topk(filtered, min(top_k, filtered.size(-1)))
            filtered[filtered < topk_values[-1]] = -float("inf")
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
            cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            cutoff = cumulative > top_p
            cutoff[1:] = cutoff[:-1].clone()
            cutoff[0] = False
            filtered[sorted_indices[cutoff]] = -float("inf")
        return filtered

    def _token_bytes(self, token_id: int) -> bytes:
        encoding = getattr(self.tokenizer, "enc", None)
        if encoding is not None and hasattr(encoding, "decode_bytes"):
            return encoding.decode_bytes([token_id])
        return self.tokenizer.decode([token_id]).encode("utf-8")

    def _forward_logits(
        self,
        seq: torch.LongTensor,
        *,
        step_idx: int,
        kv_cache=None,
    ) -> torch.Tensor:
        if kv_cache is not None:
            step_input = seq if step_idx == 0 else seq[-1:]
            logits = self.model.forward(
                step_input,
                target_seq=None,
                seqlens=None,
                schedule_cfg=None,
                kv_cache=kv_cache,
                last_logit_only=True,
            )
        else:
            input_for_model = self._left_pad_to_multiple(seq, 16, self.pad_token_id)
            seqlens = torch.tensor(
                [0, input_for_model.size(0)], dtype=torch.int32, device=self.device
            )
            logits = self.model.forward(
                input_for_model, target_seq=None, seqlens=seqlens, schedule_cfg=None
            )
        if logits.ndim == 3:
            return logits[0, -1].float()
        if logits.ndim == 2:
            return logits[-1].float()
        raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")

    def _sample_next(
        self,
        seq: torch.LongTensor,
        params: GenerationParams,
        generated_len: int,
        generator: torch.Generator,
        *,
        kv_cache=None,
    ) -> int:
        next_logits = self._forward_logits(seq, step_idx=generated_len, kv_cache=kv_cache)

        # lm_head is padded to 50304, while the tokenizer contains 50280 ids.
        next_logits[self.vocab_size :] = -float("inf")
        for token_id, bias in params.logit_bias.items():
            next_logits[token_id] += bias
        if generated_len >= params.min_new_tokens and params.assistant_end_bias:
            next_logits[self.assistant_end_id] += params.assistant_end_bias

        if params.repetition_penalty != 1.0:
            previous = torch.unique(seq)
            previous = previous[previous < self.vocab_size]
            values = next_logits[previous]
            next_logits[previous] = torch.where(
                values > 0,
                values / params.repetition_penalty,
                values * params.repetition_penalty,
            )

        if params.temperature == 0.0:
            return int(torch.argmax(next_logits).item())
        next_logits /= max(params.temperature, 1e-8)
        filtered = self._filter_logits(next_logits, params.top_k, params.top_p)
        probabilities = torch.softmax(filtered, dim=-1)
        if torch.isnan(probabilities).any() or probabilities.sum().item() <= 0:
            probabilities = torch.softmax(next_logits, dim=-1)
        return int(
            torch.multinomial(probabilities, 1, generator=generator).item()
        )

    @torch.inference_mode()
    def stream_generate(
        self, prompt_token_ids: list[int], params: GenerationParams
    ) -> Iterator[TextGenerationEvent]:
        if len(prompt_token_ids) + params.max_tokens > self.config.context_length:
            raise OpenAIRequestError(
                f"requested {len(prompt_token_ids)} prompt tokens + {params.max_tokens} "
                f"completion tokens exceeds context_length={self.config.context_length}",
                param="max_tokens",
                code="context_length_exceeded",
            )

        seed = params.seed if params.seed is not None else secrets.randbits(63)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        seq = torch.tensor(prompt_token_ids, dtype=torch.long, device=self.device)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending_text = ""
        retained_chars = max((len(stop) for stop in params.stop), default=0) - 1
        completion_tokens = 0

        with self._generation_lock:
            kv_cache = self._kv_cache
            if kv_cache is not None:
                kv_cache.reset()
            for generated_len in range(params.max_tokens):
                token_id = self._sample_next(seq, params, generated_len, generator, kv_cache=kv_cache)
                completion_tokens += 1
                seq = torch.cat(
                    [
                        seq,
                        torch.tensor([token_id], dtype=torch.long, device=self.device),
                    ]
                )

                if token_id in self.special_stop_ids:
                    pending_text += decoder.decode(b"", final=True)
                    if pending_text:
                        yield TextGenerationEvent(
                            text=pending_text, completion_tokens=completion_tokens
                        )
                    yield TextGenerationEvent(
                        finish_reason="stop", completion_tokens=completion_tokens
                    )
                    return

                pending_text += decoder.decode(self._token_bytes(token_id), final=False)
                stop_positions = [
                    pending_text.find(stop)
                    for stop in params.stop
                    if stop in pending_text
                ]
                if stop_positions:
                    visible = pending_text[: min(stop_positions)]
                    if visible:
                        yield TextGenerationEvent(
                            text=visible, completion_tokens=completion_tokens
                        )
                    yield TextGenerationEvent(
                        finish_reason="stop", completion_tokens=completion_tokens
                    )
                    return

                if retained_chars <= 0:
                    visible, pending_text = pending_text, ""
                elif len(pending_text) > retained_chars:
                    visible = pending_text[:-retained_chars]
                    pending_text = pending_text[-retained_chars:]
                else:
                    visible = ""
                if visible:
                    yield TextGenerationEvent(
                        text=visible, completion_tokens=completion_tokens
                    )

            pending_text += decoder.decode(b"", final=True)
            if pending_text:
                yield TextGenerationEvent(
                    text=pending_text, completion_tokens=completion_tokens
                )
            yield TextGenerationEvent(
                finish_reason="length", completion_tokens=completion_tokens
            )


def _validate_request(engine: Engine, request: ChatCompletionRequest) -> None:
    if request.model != engine.config.model_name:
        raise OpenAIRequestError(
            f"model {request.model!r} does not exist",
            status_code=404,
            error_type="invalid_request_error",
            param="model",
            code="model_not_found",
        )


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="alleged-re1n OpenAI-compatible server", version="1.0")

    @app.exception_handler(OpenAIRequestError)
    async def handle_openai_error(_request: Request, exc: OpenAIRequestError):
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                str(exc), error_type=exc.error_type, param=exc.param, code=exc.code
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=400,
            content=_error_payload(str(exc), param="request"),
        )

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if engine.config.api_key and request.url.path.startswith("/v1/"):
            expected = f"Bearer {engine.config.api_key}"
            if request.headers.get("authorization") != expected:
                return JSONResponse(
                    status_code=401,
                    content=_error_payload(
                        "invalid API key",
                        error_type="authentication_error",
                        code="invalid_api_key",
                    ),
                )
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": engine.config.model_name,
            "device": str(engine.device),
            "context_length": engine.config.context_length,
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.config.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "alleged-re1n",
                    "context_length": engine.config.context_length,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatCompletionRequest):
        _validate_request(engine, request)
        params = engine.resolve_params(request)
        prompt, prompt_token_ids = engine.render_prompt(request.messages)
        # Validate before StreamingResponse sends headers.
        if len(prompt_token_ids) + params.max_tokens > engine.config.context_length:
            raise OpenAIRequestError(
                f"requested {len(prompt_token_ids)} prompt tokens + {params.max_tokens} "
                f"completion tokens exceeds context_length={engine.config.context_length}",
                param="max_tokens",
                code="context_length_exceeded",
            )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        started_at = time.monotonic()
        if engine.request_logger:
            tool_names = []
            for tool in request.tools or []:
                function = tool.get("function")
                tool_names.append(
                    function.get("name")
                    if isinstance(function, dict)
                    else tool.get("name")
                )
            engine.request_logger.write(
                "request.started",
                request_id=request_id,
                process_id=os.getpid(),
                request=request.model_dump(mode="json"),
                rendered_prompt=prompt,
                prompt_tokens=len(prompt_token_ids),
                effective_generation=dataclasses.asdict(params),
                tools={
                    "received_count": len(request.tools or []),
                    "names": tool_names,
                    "ignored": bool(request.tools)
                    and not engine.config.reject_unsupported_tools,
                },
            )

        if not request.stream:
            pieces: list[str] = []
            finish_reason: str | None = None
            completion_tokens = 0
            first_token_at: float | None = None
            last_progress_tokens = 0
            try:
                for event in engine.stream_generate(prompt_token_ids, params):
                    if first_token_at is None and event.completion_tokens:
                        first_token_at = time.monotonic()
                    if event.text:
                        pieces.append(event.text)
                    if event.finish_reason:
                        finish_reason = event.finish_reason
                    completion_tokens = event.completion_tokens
                    if (
                        engine.request_logger
                        and completion_tokens >= last_progress_tokens + 50
                    ):
                        last_progress_tokens = completion_tokens
                        engine.request_logger.write(
                            "request.progress",
                            request_id=request_id,
                            elapsed_ms=round(
                                (time.monotonic() - started_at) * 1000, 3
                            ),
                            completion_tokens=completion_tokens,
                            response_chars=sum(len(piece) for piece in pieces),
                        )
            except Exception as exc:
                if engine.request_logger:
                    engine.request_logger.write(
                        "request.finished",
                        request_id=request_id,
                        status="error",
                        duration_ms=round((time.monotonic() - started_at) * 1000, 3),
                        completion_tokens=completion_tokens,
                        response="".join(pieces),
                        error=repr(exc),
                    )
                raise
            response_text = "".join(pieces)
            if engine.request_logger:
                engine.request_logger.write(
                    "request.finished",
                    request_id=request_id,
                    status="completed",
                    duration_ms=round((time.monotonic() - started_at) * 1000, 3),
                    time_to_first_token_ms=(
                        round((first_token_at - started_at) * 1000, 3)
                        if first_token_at is not None
                        else None
                    ),
                    finish_reason=finish_reason,
                    prompt_tokens=len(prompt_token_ids),
                    completion_tokens=completion_tokens,
                    response=response_text,
                )
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": engine.config.model_name,
                "system_fingerprint": "alleged-re1n-engine-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response_text},
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_token_ids),
                    "completion_tokens": completion_tokens,
                    "total_tokens": len(prompt_token_ids) + completion_tokens,
                },
            }

        include_usage = bool(
            request.stream_options
            and request.stream_options.get("include_usage", False)
        )

        def event_stream() -> Iterator[str]:
            base = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": engine.config.model_name,
                "system_fingerprint": "alleged-re1n-engine-v1",
            }
            yield _sse(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
            )
            completion_tokens = 0
            pieces: list[str] = []
            finish_reason: str | None = None
            first_token_at: float | None = None
            last_progress_tokens = 0
            status = "client_disconnected"
            error: str | None = None
            generation = engine.stream_generate(prompt_token_ids, params)
            try:
                for event in generation:
                    completion_tokens = event.completion_tokens
                    if first_token_at is None and event.completion_tokens:
                        first_token_at = time.monotonic()
                    if event.text:
                        pieces.append(event.text)
                        yield _sse(
                            {
                                **base,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": event.text},
                                        "logprobs": None,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    if (
                        engine.request_logger
                        and completion_tokens >= last_progress_tokens + 50
                    ):
                        last_progress_tokens = completion_tokens
                        engine.request_logger.write(
                            "request.progress",
                            request_id=request_id,
                            elapsed_ms=round(
                                (time.monotonic() - started_at) * 1000, 3
                            ),
                            completion_tokens=completion_tokens,
                            response_chars=sum(len(piece) for piece in pieces),
                        )
                    if event.finish_reason:
                        finish_reason = event.finish_reason
                        yield _sse(
                            {
                                **base,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "logprobs": None,
                                        "finish_reason": event.finish_reason,
                                    }
                                ],
                            }
                        )
                status = "completed"
                if include_usage:
                    yield _sse(
                        {
                            **base,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": len(prompt_token_ids),
                                "completion_tokens": completion_tokens,
                                "total_tokens": len(prompt_token_ids)
                                + completion_tokens,
                            },
                        }
                    )
            except GeneratorExit:
                raise
            except Exception as exc:
                status = "error"
                error = repr(exc)
                yield _sse(
                    _error_payload(str(exc), error_type="server_error", code="generation_error")
                )
            finally:
                generation.close()
                if engine.request_logger:
                    engine.request_logger.write(
                        "request.finished",
                        request_id=request_id,
                        status=status,
                        duration_ms=round((time.monotonic() - started_at) * 1000, 3),
                        time_to_first_token_ms=(
                            round((first_token_at - started_at) * 1000, 3)
                            if first_token_at is not None
                            else None
                        ),
                        finish_reason=finish_reason,
                        prompt_tokens=len(prompt_token_ids),
                        completion_tokens=completion_tokens,
                        response="".join(pieces),
                        error=error,
                    )
            if status != "client_disconnected":
                yield _sse("[DONE]")

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="d11-et32-instruct-pr-po")
    parser.add_argument("--step", type=int, default=2439)
    parser.add_argument("--tokenizer", default="pretrained")
    parser.add_argument("--model-name", default="d11-et32-instruct-pr-po")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--request-log",
        default=None,
        metavar="PATH",
        help=(
            "append full request messages, rendered prompts, responses, tools, "
            "and timings to a sensitive JSONL file"
        ),
    )
    parser.add_argument(
        "--reject-unsupported-tools",
        action="store_true",
        help=(
            "return HTTP 400 when a request supplies tools; by default tool "
            "definitions are accepted and ignored for Onyx compatibility"
        ),
    )
    parser.add_argument("--context-length", type=int, default=16384)
    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="disable KV caching and recompute the full sequence at every token",
    )
    parser.add_argument("--quality-tested-context", type=int, default=4096)
    parser.add_argument(
        "--ws-short",
        type=int,
        default=None,
        help=(
            "override the checkpoint short attention window; must be supplied "
            "together with --ws-long"
        ),
    )
    parser.add_argument(
        "--ws-long",
        type=int,
        default=None,
        help=(
            "override the checkpoint long attention window; must be supplied "
            "together with --ws-short"
        ),
    )
    parser.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--no-default-system", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--assistant-end-bias", type=float, default=5.0)
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=0,
        help="number of generated tokens before assistant-end bias becomes active",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.context_length <= 0:
        raise SystemExit("--context-length must be positive")
    if args.quality_tested_context <= 0:
        raise SystemExit("--quality-tested-context must be positive")
    if (args.ws_short is None) != (args.ws_long is None):
        raise SystemExit("--ws-short and --ws-long must be supplied together")
    if args.ws_short is not None and (args.ws_short <= 0 or args.ws_long <= 0):
        raise SystemExit("--ws-short and --ws-long must be positive")
    if args.context_length > args.quality_tested_context:
        print(
            f"WARNING: context_length={args.context_length} exceeds the "
            f"quality-tested {args.quality_tested_context}-token range. "
            "Quality and performance above that range are not guaranteed.",
            file=sys.stderr,
        )

    torch.set_float32_matmul_precision("high")
    from inference.loader import load_model
    from tokenizer import get_tokenizer

    request_logger = RequestAuditLogger(args.request_log) if args.request_log else None
    if request_logger:
        print(
            f"WARNING: full prompts and responses will be logged to "
            f"{request_logger.path}",
            file=sys.stderr,
        )

    allocated_context = ((args.context_length + 15) // 16) * 16
    ws_override = (
        None
        if args.ws_short is None
        else (args.ws_short, args.ws_long)
    )
    model = load_model(
        args.step,
        args.checkpoint,
        device=args.device,
        max_context=allocated_context,
        ws=ws_override,
    )
    print(
        f"Attention windows: {model.ws} "
        f"({'checkpoint metadata' if ws_override is None else 'CLI override'}); "
        "YaRN replay: 3->7->11->13"
    )
    tokenizer = get_tokenizer(args.tokenizer)
    config = ServerConfig(
        model_name=args.model_name,
        context_length=args.context_length,
        quality_tested_context=args.quality_tested_context,
        system_prompt=None if args.no_default_system else args.system,
        api_key=args.api_key,
        reject_unsupported_tools=args.reject_unsupported_tools,
        use_kv_cache=not args.no_kv_cache,
    )
    defaults = GenerationDefaults(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        assistant_end_bias=args.assistant_end_bias,
        min_new_tokens=args.min_new_tokens,
        seed=args.seed,
    )
    engine = Engine(
        model,
        tokenizer,
        config=config,
        defaults=defaults,
        device=args.device,
        request_logger=request_logger,
    )
    app = create_app(engine)

    import uvicorn

    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1, reload=False)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
