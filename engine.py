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
import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Literal

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from chat_template import render_chat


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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.defaults = defaults
        self.device = torch.device(device)
        self.vocab_size = int(tokenizer.get_vocab_size())
        self.pad_token_id = 0  # Preserve interact.py / LegacyGPT.generate behavior.
        self.assistant_end_id = tokenizer.encode_special("<|assistant_end|>")
        self.special_stop_ids = {
            tokenizer.encode_special(token) for token in SPECIAL_STOP_TOKENS
        }
        self._generation_lock = threading.Lock()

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
        if request.tools and request.tool_choice not in ("none", {"type": "none"}):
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
                if request.temperature is None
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
            cutoff[0] = False
            filtered[sorted_indices[cutoff]] = -float("inf")
        return filtered

    def _token_bytes(self, token_id: int) -> bytes:
        encoding = getattr(self.tokenizer, "enc", None)
        if encoding is not None and hasattr(encoding, "decode_bytes"):
            return encoding.decode_bytes([token_id])
        return self.tokenizer.decode([token_id]).encode("utf-8")

    def _sample_next(
        self,
        seq: torch.LongTensor,
        params: GenerationParams,
        generated_len: int,
        generator: torch.Generator,
    ) -> int:
        input_for_model = self._left_pad_to_multiple(seq, 16, self.pad_token_id)
        seqlens = torch.tensor(
            [0, input_for_model.size(0)], dtype=torch.int32, device=self.device
        )
        logits = self.model.forward(
            input_for_model, target_seq=None, seqlens=seqlens, schedule_cfg=None
        )
        if logits.ndim == 3:
            next_logits = logits[0, -1].float()
        elif logits.ndim == 2:
            next_logits = logits[-1].float()
        else:
            raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")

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
            for generated_len in range(params.max_tokens):
                token_id = self._sample_next(seq, params, generated_len, generator)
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
        _prompt, prompt_token_ids = engine.render_prompt(request.messages)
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

        if not request.stream:
            pieces: list[str] = []
            finish_reason: str | None = None
            completion_tokens = 0
            for event in engine.stream_generate(prompt_token_ids, params):
                if event.text:
                    pieces.append(event.text)
                if event.finish_reason:
                    finish_reason = event.finish_reason
                completion_tokens = event.completion_tokens
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": engine.config.model_name,
                "system_fingerprint": "alleged-re1n-engine-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(pieces)},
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
            try:
                for event in engine.stream_generate(prompt_token_ids, params):
                    completion_tokens = event.completion_tokens
                    if event.text:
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
                    if event.finish_reason:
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
            except Exception as exc:
                yield _sse(
                    _error_payload(str(exc), error_type="server_error", code="generation_error")
                )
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
    parser.add_argument("--model-name", default="alleged-re1n")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--context-length", type=int, default=16384)
    parser.add_argument("--quality-tested-context", type=int, default=4096)
    parser.add_argument("--ws-short", type=int, default=6)
    parser.add_argument("--ws-long", type=int, default=20)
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
    if args.context_length > args.quality_tested_context:
        print(
            f"WARNING: context_length={args.context_length} exceeds the "
            f"quality-tested {args.quality_tested_context}-token range. "
            "Quality and performance above that range are not guaranteed.",
            file=sys.stderr,
        )

    torch.set_float32_matmul_precision("high")
    from load_moe_et import load_model
    from tokenizer import get_tokenizer

    allocated_context = ((args.context_length + 15) // 16) * 16
    model = load_model(
        args.step,
        args.checkpoint,
        device=args.device,
        max_context=allocated_context,
        ws=(args.ws_short, args.ws_long),
    )
    tokenizer = get_tokenizer(args.tokenizer)
    config = ServerConfig(
        model_name=args.model_name,
        context_length=args.context_length,
        quality_tested_context=args.quality_tested_context,
        system_prompt=None if args.no_default_system else args.system,
        api_key=args.api_key,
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
        model, tokenizer, config=config, defaults=defaults, device=args.device
    )
    app = create_app(engine)

    import uvicorn

    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1, reload=False)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
