import os
import unittest

os.environ.setdefault("FLASH_ATTN_BACKEND", "naive")

import torch

from engine import (
    ChatCompletionRequest,
    Engine,
    GenerationDefaults,
    OpenAIRequestError,
    ServerConfig,
    create_app,
)


class _FakeEncoding:
    _bytes = {3: b"H", 4: b"i"}

    def decode_bytes(self, token_ids):
        return b"".join(self._bytes.get(token_id, b"") for token_id in token_ids)


class _FakeTokenizer:
    enc = _FakeEncoding()
    _special = {
        "<|assistant_end|>": 8,
        "<|user_start|>": 9,
        "<|system_start|>": 10,
        "<|endoftext|>": 11,
    }

    def get_vocab_size(self):
        return 12

    def encode_special(self, token):
        return self._special[token]

    def encode(self, _text):
        return [1, 2]

    def decode(self, token_ids):
        return self.enc.decode_bytes(token_ids).decode("utf-8")


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def forward(self, input_ids, **_kwargs):
        output_ids = (3, 4, 8)
        token_id = output_ids[min(self.calls, len(output_ids) - 1)]
        self.calls += 1
        logits = torch.full((1, input_ids.size(0), 16), -100.0)
        logits[0, -1, token_id] = 100.0
        return logits


class _FakeModelWithInvalidPaddedLogit(_FakeModel):
    def forward(self, input_ids, **_kwargs):
        logits = torch.full((1, input_ids.size(0), 16), -100.0)
        if self.calls == 0:
            logits[0, -1, 15] = 100.0
            logits[0, -1, 3] = 90.0
        else:
            logits[0, -1, 8] = 100.0
        self.calls += 1
        return logits


def _request(**overrides):
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "max_tokens": 8,
    }
    body.update(overrides)
    return ChatCompletionRequest.model_validate(body)


class EngineGenerationTests(unittest.TestCase):
    def setUp(self):
        self.model = _FakeModel()
        self.engine = Engine(
            self.model,
            _FakeTokenizer(),
            config=ServerConfig(
                model_name="test-model", context_length=64, system_prompt="system"
            ),
            defaults=GenerationDefaults(min_new_tokens=0),
            device="cpu",
        )
        app = create_app(self.engine)
        self.chat_endpoint = next(
            route.endpoint
            for route in app.routes
            if getattr(route, "path", None) == "/v1/chat/completions"
        )

    def test_generation_stops_on_assistant_end(self):
        request = _request()
        params = self.engine.resolve_params(request)
        _, prompt_ids = self.engine.render_prompt(request.messages)
        events = list(self.engine.stream_generate(prompt_ids, params))

        self.assertEqual("".join(event.text for event in events), "Hi")
        self.assertEqual(events[-1].finish_reason, "stop")
        self.assertEqual(events[-1].completion_tokens, 3)

    def test_assistant_end_bias_is_active_from_token_zero_by_default(self):
        params = self.engine.resolve_params(_request())
        self.assertEqual(params.min_new_tokens, 0)
        self.assertEqual(params.assistant_end_bias, 5.0)

    def test_request_stop_string_is_not_returned(self):
        request = _request(stop="i")
        params = self.engine.resolve_params(request)
        _, prompt_ids = self.engine.render_prompt(request.messages)
        events = list(self.engine.stream_generate(prompt_ids, params))

        self.assertEqual("".join(event.text for event in events), "H")
        self.assertEqual(events[-1].finish_reason, "stop")
        self.assertEqual(events[-1].completion_tokens, 2)

    def test_padded_logits_outside_tokenizer_vocab_are_masked(self):
        self.engine.model = _FakeModelWithInvalidPaddedLogit()
        request = _request()
        params = self.engine.resolve_params(request)
        _, prompt_ids = self.engine.render_prompt(request.messages)
        events = list(self.engine.stream_generate(prompt_ids, params))

        self.assertEqual("".join(event.text for event in events), "H")
        self.assertEqual(events[-1].finish_reason, "stop")

    def test_request_system_prompt_overrides_server_default(self):
        request = _request(
            messages=[
                {"role": "system", "content": "request system"},
                {"role": "user", "content": "hello"},
            ]
        )
        messages = self.engine._messages_for_prompt(request.messages)
        self.assertEqual(
            [message for message in messages if message["role"] == "system"],
            [{"role": "system", "content": "request system"}],
        )

    def test_context_limit_is_enforced(self):
        request = _request(max_tokens=63)
        params = self.engine.resolve_params(request)
        _, prompt_ids = self.engine.render_prompt(request.messages)
        with self.assertRaisesRegex(OpenAIRequestError, "context_length"):
            list(self.engine.stream_generate(prompt_ids, params))

    def test_native_tools_fail_explicitly(self):
        request = _request(
            tools=[{"type": "function", "function": {"name": "search"}}],
            tool_choice="auto",
        )
        with self.assertRaisesRegex(OpenAIRequestError, "tool calls"):
            self.engine.resolve_params(request)

    def test_non_stream_openai_response_shape(self):
        response = self.chat_endpoint(_request())
        self.assertEqual(response["object"], "chat.completion")
        self.assertEqual(response["choices"][0]["message"]["content"], "Hi")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["completion_tokens"], 3)

    def test_stream_response_uses_sse_media_type(self):
        response = self.chat_endpoint(
            _request(stream=True, stream_options={"include_usage": True})
        )
        self.assertEqual(response.media_type, "text/event-stream")


class NaiveAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpt_moe_h import _naive_flash_attn_varlen

        cls.attention = staticmethod(_naive_flash_attn_varlen)

    def test_varlen_segments_do_not_attend_across_boundaries(self):
        q = torch.zeros(4, 1, 1)
        k = torch.zeros(4, 1, 1)
        v = torch.tensor([[[1.0]], [[3.0]], [[100.0]], [[300.0]]])
        cu = torch.tensor([0, 2, 4], dtype=torch.int32)

        output = self.attention(
            q,
            k,
            v,
            causal=True,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            window_size=(-1, -1),
        )

        self.assertTrue(torch.allclose(output[:, 0, 0], torch.tensor([1, 2, 100, 200.0])))

    def test_left_window_is_honored(self):
        q = torch.zeros(4, 1, 1)
        k = torch.zeros(4, 1, 1)
        v = torch.tensor([[[1.0]], [[2.0]], [[4.0]], [[8.0]]])
        cu = torch.tensor([0, 4], dtype=torch.int32)

        output = self.attention(
            q,
            k,
            v,
            causal=True,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            window_size=(1, 0),
        )

        self.assertTrue(
            torch.allclose(output[:, 0, 0], torch.tensor([1.0, 1.5, 3.0, 6.0]))
        )


if __name__ == "__main__":
    unittest.main()
