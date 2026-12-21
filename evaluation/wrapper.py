import logging
from typing import List, Optional, Tuple

import torch
from lm_eval.api.instance import Instance
from lm_eval.api.model import (
    TemplateLM,  # TemplateLM реализует общую логику token handling
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EvalLM(TemplateLM):
    """LM wrapper for the custom GPT model.

    Usage:
        lm = EvalLM(model=model, tokenizer=tokenizer, device="cuda:0", max_seq_len=2048)
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str = "cpu",
        max_seq_len: Optional[int] = None,
        gen_batch_size: int = 32,
        use_kv_cache: Optional[bool] = None,
        pad_to_multiple: Optional[int] = None,
    ):
        """
        model: pytorch nn.Module instance (the GPT class instance)
        tokenizer: instance of RustBPETokenizer (from your code)
        device: "cpu" or "cuda:0" etc.
        max_seq_len: optional model context window (default: tries to read from model, else 2048)
        gen_batch_size: number of sequences generated in parallel when KV cache is disabled
        use_kv_cache: use KV-cached unpadded generation when supported by model (default: auto)
        pad_to_multiple: optional left-padding multiple for legacy models (default: None for
            KV-capable models, 16 for legacy models)
        """
        super().__init__()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self.gen_batch_size = max(1, int(gen_batch_size))

        if max_seq_len is not None:
            self.max_seq_len = int(max_seq_len)
        else:
            self.max_seq_len = int(getattr(model, "max_seq_len", getattr(model, "seq_len", 2048)))

        supports_kv_cache = hasattr(model, "allocate_kv_cache")
        self.use_kv_cache = supports_kv_cache if use_kv_cache is None else bool(use_kv_cache)
        if pad_to_multiple is None:
            self.pad_to_multiple = None if supports_kv_cache else 16
        elif pad_to_multiple <= 1:
            self.pad_to_multiple = None
        else:
            self.pad_to_multiple = int(pad_to_multiple)
        self._kv_cache = None
        self._used_chat_template = False

    # -------------------------
    # TemplateLM required parts
    # -------------------------
    @property
    def device(self):
        return self._device

    @property
    def eot_token_id(self) -> int:
        # in your tokenizer get_bos_token_id returns the special BOS/EOT id used in your code
        return self.tokenizer.get_bos_token_id()

    @property
    def prefix_token_id(self):
        # TemplateLM expects prefix token used when context is empty
        return self.eot_token_id

    def tok_encode(self, string: str, add_special_tokens: Optional[bool] = None, **kwargs) -> List[int]:
        """Delegate to RustBPETokenizer.encode."""
        if add_special_tokens:
            return self.tokenizer.encode(string, prepend=self.tokenizer.get_bos_token_id())
        return self.tokenizer.encode(string)

    def _left_pad_to_multiple(self, ids: list[int], multiple: int, pad_id: int = 0):
        """Return (padded_tensor, pad_len)."""
        length = len(ids)
        pad_len = (multiple - (length % multiple)) % multiple
        if pad_len == 0:
            return torch.tensor(ids, dtype=torch.long, device=self.device), 0
        pad = torch.full((pad_len,), pad_id, dtype=torch.long, device=self.device)
        return torch.cat([pad, torch.tensor(ids, dtype=torch.long, device=self.device)], dim=0), pad_len

    def _prepare_input_ids(self, ids: list[int], pad_id: int = 0) -> Tuple[torch.Tensor, int]:
        if self.pad_to_multiple is None:
            return torch.tensor(ids, dtype=torch.long, device=self.device), 0
        return self._left_pad_to_multiple(ids, multiple=self.pad_to_multiple, pad_id=pad_id)

    def _ensure_kv_cache(self, needed_len: int):
        if self._kv_cache is not None and self._kv_cache.max_seq_len >= needed_len:
            return self._kv_cache

        default_cap = min(self.max_seq_len, 4096)
        target_cap = max(default_cap, needed_len)
        model_cap = getattr(self.model, "max_seq_len", None)
        if model_cap is not None:
            target_cap = min(target_cap, int(model_cap))
        if target_cap < needed_len:
            raise ValueError(
                f"Requested sequence length {needed_len} exceeds model max_seq_len={model_cap}"
            )

        cache_dtype = torch.bfloat16
        for block in getattr(self.model, "blocks", ()):
            attn = getattr(block, "attn", None)
            if attn is not None and hasattr(attn, "qkvo_w"):
                cache_dtype = attn.qkvo_w.dtype
                break

        self._kv_cache = self.model.allocate_kv_cache(
            max_seq_len=target_cap,
            dtype=cache_dtype,
            device=self.device,
        )
        return self._kv_cache

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Render messages with the shared SFT chat template (see ``chat_template.py``).

        lm-eval-harness calls this when ``apply_chat_template=True`` is passed
        (``lm_eval/evaluator.py`` resolves ``getattr(lm, "apply_chat_template", None)``).
        """
        from tokenizer.chat_template import render_chat

        self._used_chat_template = True
        return render_chat(
            chat_history,
            add_generation_prompt=add_generation_prompt,
            include_bos=True,
        )

    # -------------------------
    # Core: scoring continuation tokens
    # -------------------------
    def _loglikelihood_tokens(self, new_reqs: List[tuple], disable_tqdm: bool = False) -> List[Tuple[float, bool]]:
        """
        new_reqs: list of tuples ((context, continuation), context_enc, continuation_enc)
        returns list[(logprob: float, is_greedy: bool)]
        """
        results = []
        pad_id = 0

        self.model.eval()
        with torch.no_grad():
            for (ctx_cont_pair, context_enc, continuation_enc) in tqdm(
                new_reqs,
                disable=disable_tqdm,
                desc="Loglikelihood",
                unit="req",
            ):
                whole = list(context_enc) + list(continuation_enc)
                if len(continuation_enc) == 0:
                    results.append((0.0, 1))
                    continue

                context_len = len(context_enc)
                max_whole = int(self.max_seq_len) + 1
                if len(whole) > max_whole:
                    drop = len(whole) - max_whole
                    whole = whole[drop:]
                    context_len = max(0, context_len - drop)

                input_ids = whole[:-1]
                target_ids = whole[1:]
                if len(input_ids) == 0:
                    results.append((0.0, 1))
                    continue

                input_tensor, pad_len = self._prepare_input_ids(input_ids, pad_id=pad_id)
                seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)

                logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                if logits is None:
                    raise RuntimeError("Model.forward returned None for logits")
                logits2d = logits[0].float() if logits.ndim == 3 else logits.float()
                log_probs = torch.log_softmax(logits2d, dim=-1)

                first_logit_index = pad_len + max(0, context_len - 1)

                total_logprob = 0.0
                is_greedy = True
                for i_rel, _tok in enumerate(continuation_enc):
                    logit_idx = first_logit_index + i_rel
                    target_index = logit_idx - pad_len
                    if target_index < 0 or target_index >= len(target_ids) or logit_idx < 0 or logit_idx >= log_probs.size(0):
                        total_logprob += -1e9
                        is_greedy = False
                        continue

                    target_id = int(target_ids[target_index])
                    lp = float(log_probs[logit_idx, target_id].item())
                    total_logprob += lp

                    predicted_id = int(torch.argmax(log_probs[logit_idx]).item())
                    if predicted_id != target_id:
                        is_greedy = False

                results.append((total_logprob, 1 if is_greedy else 0))

        return results

    # -------------------------
    # Rolling loglikelihood (perplexity-style)
    # -------------------------
    def loglikelihood_rolling(self, requests: List[Instance], disable_tqdm: bool = False) -> List[float]:
        """
        Chunked implementation:
        - toks includes BOS (we expect tokenizer.encode(text, prepend=bos) was used)
        - chunk_size = self.max_seq_len (max context length)
        - stride = chunk_size - 1
        Returns list[float] of total log-probabilities per document.
        """
        outputs: List[float] = []
        pad_id = getattr(self.tokenizer, "pad_token_id", 0)

        self.model.eval()
        with torch.no_grad():
            for req in tqdm(requests, disable=disable_tqdm, desc="Loglikelihood rolling", unit="doc"):
                text = req.args[0]
                bos = self.tokenizer.get_bos_token_id()
                toks = self.tokenizer.encode(text, prepend=bos)
                n = len(toks)
                if n <= 1:
                    outputs.append(0.0)
                    continue

                chunk_size = int(self.max_seq_len)
                if chunk_size <= 1:
                    total_ll = 0.0
                    for k in range(1, n):
                        input_ids = toks[:k]
                        input_tensor, _pad_len = self._prepare_input_ids(input_ids, pad_id=pad_id)
                        seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)
                        logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                        logits2d = logits[0].float() if logits.ndim == 3 else logits.float()
                        last_logp = torch.log_softmax(logits2d[-1, :], dim=-1)[toks[k]].item()
                        total_ll += float(last_logp)
                    outputs.append(float(total_ll))
                    continue

                stride = chunk_size - 1
                starts = list(range(0, max(0, n - 1), stride))
                if len(starts) == 0 or starts[-1] < max(0, n - chunk_size):
                    last_start = max(0, n - chunk_size)
                    if len(starts) == 0 or starts[-1] != last_start:
                        starts.append(last_start)

                predicted = [False] * n
                total_ll = 0.0

                for s in starts:
                    e = min(s + chunk_size, n)
                    context = toks[s:e]
                    if len(context) <= 1:
                        continue

                    input_ids = context[:-1]
                    target_ids = context[1:]
                    input_tensor, pad_len = self._prepare_input_ids(input_ids, pad_id=pad_id)
                    seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)

                    logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                    if logits is None:
                        raise RuntimeError("Model returned no logits")
                    logits2d = logits[0].float() if logits.ndim == 3 else logits.float()
                    log_probs = torch.log_softmax(logits2d, dim=-1)

                    for j, tgt in enumerate(target_ids):
                        global_tgt_idx = s + 1 + j
                        if predicted[global_tgt_idx]:
                            continue
                        logit_idx = pad_len + j
                        if logit_idx < 0 or logit_idx >= log_probs.size(0):
                            continue
                        total_ll += float(log_probs[logit_idx, int(tgt)].item())
                        predicted[global_tgt_idx] = True

                outputs.append(float(total_ll))

        return outputs

    # -------------------------
    # Generation
    # -------------------------
    @staticmethod
    def _top_k_top_p_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0) -> torch.Tensor:
        logits = logits.clone()
        if top_k and top_k > 0:
            topk_vals, _ = torch.topk(logits, min(int(top_k), logits.size(-1)))
            logits[logits < topk_vals[-1]] = -float("inf")
        if top_p and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cumulative_probs > top_p
            cutoff[1:] = cutoff[:-1].clone()
            cutoff[0] = False
            logits[sorted_indices[cutoff]] = -float("inf")
        return logits

    @staticmethod
    def _slice_until(text: str, untils: Optional[List[str]]) -> str:
        if not untils:
            return text
        earliest_pos = None
        for stop in untils:
            if not stop:
                continue
            pos = text.find(stop)
            if pos != -1 and (earliest_pos is None or pos < earliest_pos):
                earliest_pos = pos
        if earliest_pos is not None:
            return text[:earliest_pos]
        return text

    def _select_next_token(
        self,
        last_logits: torch.Tensor,
        *,
        seen_token_ids: List[int],
        generated_len: int,
        temperature: float,
        top_k: int,
        top_p: float,
        do_sample: bool,
        repetition_penalty: float,
        logit_bias: Optional[dict[int, float]],
        min_new_tokens: int,
    ) -> int:
        logits = last_logits.float().clone()
        real_vocab = self.tokenizer.get_vocab_size() if hasattr(self.tokenizer, "get_vocab_size") else None
        if real_vocab is not None and real_vocab < logits.size(0):
            logits[real_vocab:] = -float("inf")

        if logit_bias and generated_len >= min_new_tokens:
            for token_id, bias in logit_bias.items():
                if 0 <= token_id < logits.size(0):
                    logits[token_id] += bias

        if repetition_penalty != 1.0 and seen_token_ids:
            prev_tokens = torch.unique(torch.tensor(seen_token_ids, dtype=torch.long, device=self.device))
            prev_tokens = prev_tokens[prev_tokens < logits.size(0)]
            if prev_tokens.numel() > 0:
                logits_at_prev = logits[prev_tokens]
                pos_mask = logits_at_prev > 0
                if pos_mask.any():
                    logits[prev_tokens[pos_mask]] = logits_at_prev[pos_mask] / repetition_penalty
                if (~pos_mask).any():
                    logits[prev_tokens[~pos_mask]] = logits_at_prev[~pos_mask] * repetition_penalty

        use_sampling = do_sample and temperature > 0.0
        if use_sampling:
            if temperature != 1.0:
                logits = logits / temperature
            if (top_k and top_k > 0) or (top_p and 0.0 < top_p < 1.0):
                filtered = self._top_k_top_p_filter(logits, top_k=top_k, top_p=top_p)
            else:
                filtered = logits
            probs = torch.softmax(filtered, dim=-1)
            return int(torch.multinomial(probs, num_samples=1).item())
        return int(torch.argmax(logits).item())

    def _generate_single_kv(
        self,
        context: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        do_sample: bool,
        eos_token_id: Optional[int],
        pad_token_id: int,
        untils: Optional[List[str]],
        repetition_penalty: float = 1.0,
        logit_bias: Optional[dict[int, float]] = None,
        min_new_tokens: int = 0,
    ) -> str:
        """Unpadded single-sequence generation using pre-allocated KVCache."""
        if max_new_tokens <= 0:
            return ""

        prompt_ids = self.tokenizer.encode(context)
        if len(prompt_ids) == 0:
            prompt_ids = [pad_token_id]

        model_cap = getattr(self.model, "max_seq_len", None)
        if model_cap is not None:
            max_prompt = max(1, int(model_cap) - max_new_tokens)
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]

        kv_cache = self._ensure_kv_cache(len(prompt_ids) + max_new_tokens)
        kv_cache.reset()

        gen_toks: List[int] = []
        seen_tokens = list(prompt_ids)

        with torch.no_grad():
            step_input = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
            for _step in range(max_new_tokens):
                logits = self.model.forward(
                    step_input,
                    target_seq=None,
                    seqlens=None,
                    schedule_cfg=None,
                    kv_cache=kv_cache,
                    last_logit_only=True,
                )
                if logits is None:
                    raise RuntimeError("Model.forward returned None for logits")
                last_logits = logits[0, -1].float() if logits.ndim == 3 else logits[-1].float()

                next_token_id = self._select_next_token(
                    last_logits,
                    seen_token_ids=seen_tokens,
                    generated_len=len(gen_toks),
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    repetition_penalty=repetition_penalty,
                    logit_bias=logit_bias,
                    min_new_tokens=min_new_tokens,
                )

                if eos_token_id is not None and next_token_id == eos_token_id:
                    break

                gen_toks.append(next_token_id)
                seen_tokens.append(next_token_id)
                if len(gen_toks) >= max_new_tokens:
                    break
                if untils:
                    text = self.tokenizer.decode(gen_toks)
                    if any(stop in text for stop in untils):
                        break

                step_input = torch.tensor([next_token_id], dtype=torch.long, device=self.device)

        return self._slice_until(self.tokenizer.decode(gen_toks), untils)

    def _generate_batch(
        self,
        contexts: List[str],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        do_sample: bool,
        eos_token_id: Optional[int],
        pad_token_id: int,
        untils: Optional[List[str]],
        repetition_penalty: float = 1.0,
        logit_bias: Optional[dict[int, float]] = None,
        min_new_tokens: int = 0,
    ) -> List[str]:
        """Legacy batched varlen generation path used when KV cache is disabled."""
        n = len(contexts)
        if n == 0 or max_new_tokens <= 0:
            return [""] * n

        base: List[List[int]] = []
        for ctx in contexts:
            ids = self.tokenizer.encode(ctx)
            if len(ids) == 0:
                ids = [pad_token_id]
            base.append(ids)

        gen_toks: List[List[int]] = [[] for _ in range(n)]
        active = list(range(n))

        with torch.no_grad():
            while active:
                parts = []
                seqlens = [0]
                for i in active:
                    seq = base[i] + gen_toks[i]
                    part_t, pad_len = self._prepare_input_ids(seq, pad_id=pad_token_id)
                    parts.append(part_t)
                    seqlens.append(seqlens[-1] + pad_len + len(seq))

                input_ids = parts[0] if len(parts) == 1 else torch.cat(parts)
                seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device=self.device)
                lens = seqlens_t[1:] - seqlens_t[:-1]
                pos = torch.arange(int(seqlens_t[-1]), dtype=torch.long, device=self.device) - torch.repeat_interleave(
                    seqlens_t[:-1], lens
                )

                logits = self.model.forward(input_ids, target_seq=None, seqlens=seqlens_t, schedule_cfg=None, pos=pos)
                if logits is None:
                    raise RuntimeError("Model.forward returned None for logits")
                logits2d = logits[0].float() if logits.ndim == 3 else logits.float()

                next_active = []
                for j, i in enumerate(active):
                    last_logits = logits2d[seqlens[j + 1] - 1]
                    next_token_id = self._select_next_token(
                        last_logits,
                        seen_token_ids=base[i] + gen_toks[i],
                        generated_len=len(gen_toks[i]),
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        do_sample=do_sample,
                        repetition_penalty=repetition_penalty,
                        logit_bias=logit_bias,
                        min_new_tokens=min_new_tokens,
                    )

                    if eos_token_id is not None and next_token_id == eos_token_id:
                        continue
                    gen_toks[i].append(next_token_id)
                    if len(gen_toks[i]) >= max_new_tokens:
                        continue
                    if untils:
                        text = self.tokenizer.decode(gen_toks[i])
                        if any(stop in text for stop in untils):
                            continue
                    next_active.append(i)
                active = next_active

        return [self._slice_until(self.tokenizer.decode(toks), untils) for toks in gen_toks]

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False) -> List[str]:
        """Generate continuations for lm-eval requests.

        Uses unpadded KV-cached decoding when supported by the model, falling back to
        the legacy varlen batch loop for legacy models or when use_kv_cache=False.
        """
        outputs: List[Optional[str]] = [None] * len(requests)
        self.model.eval()

        groups: dict = {}
        for idx, req in enumerate(requests):
            context, gen_kwargs = req.args
            gen_kwargs = {} if gen_kwargs is None else dict(gen_kwargs)
            key = repr(sorted((k, repr(v)) for k, v in gen_kwargs.items()))
            group = groups.setdefault(key, [gen_kwargs, []])
            group[1].append((idx, context))

        for gk, items in groups.values():
            max_new_tokens = int(gk.get("max_gen_toks", gk.get("max_new_tokens", 128)))
            temperature = float(gk.get("temperature", 0.6))
            top_k = int(gk.get("top_k", 40))
            top_p = float(gk.get("top_p", 0.9))
            do_sample = bool(gk.get("do_sample", False))
            if "eos_token_id" in gk:
                eos_token_id = gk["eos_token_id"]
            elif self._used_chat_template:
                try:
                    eos_token_id = self.tokenizer.encode_special("<|assistant_end|>")
                except Exception:
                    eos_token_id = self.tokenizer.get_bos_token_id()
            else:
                eos_token_id = self.tokenizer.get_bos_token_id()
            eos_token_id = int(eos_token_id) if eos_token_id is not None else None
            pad_token_id = int(gk.get("pad_token_id", 0))
            repetition_penalty = float(gk.get("repetition_penalty", 1.0))
            untils = gk.get("until", gk.get("stop", None))
            if isinstance(untils, str):
                untils = [untils]
            if untils:
                untils = [str(u) for u in untils]
            logit_bias = gk.get("logit_bias", None)
            min_new_tokens = int(gk.get("min_new_tokens", 0))

            pbar = tqdm(total=len(items), disable=disable_tqdm, desc=f"Generate [{max_new_tokens}]", unit="req")
            if self.use_kv_cache:
                for idx, context in items:
                    outputs[idx] = self._generate_single_kv(
                        context,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        do_sample=do_sample,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                        untils=untils,
                        repetition_penalty=repetition_penalty,
                        logit_bias=logit_bias,
                        min_new_tokens=min_new_tokens,
                    )
                    pbar.update(1)
            else:
                for start in range(0, len(items), self.gen_batch_size):
                    chunk = items[start : start + self.gen_batch_size]
                    texts = self._generate_batch(
                        [context for _, context in chunk],
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        do_sample=do_sample,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                        untils=untils,
                        repetition_penalty=repetition_penalty,
                        logit_bias=logit_bias,
                        min_new_tokens=min_new_tokens,
                    )
                    for (idx, _), text in zip(chunk, texts):
                        outputs[idx] = text
                    pbar.update(len(chunk))
            pbar.close()

        return outputs

    # for caching / reproducibility
    @property
    def tokenizer_name(self) -> str:
        try:
            name = f"rustbpe-vocab-{self.tokenizer.get_vocab_size()}"
        except Exception:
            name = "rustbpe"
        return name + "-chat"
