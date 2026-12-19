import sys
sys.path.append("/teamspace/studios/this_studio/lmeh")
from typing import List, Tuple, Optional
import torch
import math
from tqdm import tqdm
from lm_eval.api.model import TemplateLM  # TemplateLM реализует общую логику token handling
from lm_eval.api.instance import Instance
import logging

logger = logging.getLogger(__name__)


class EvalLM(TemplateLM):
    """
    LM wrapper for the custom GPT model

    Usage:
        lm = MyCustomLM(model=model, tokenizer=tokenizer, device="cuda:0", max_seq_len=2048)
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str = "cpu",
        max_seq_len: Optional[int] = None,
        gen_batch_size: int = 32,
    ):
        """
        model: pytorch nn.Module instance (the GPT class instance)
        tokenizer: instance of RustBPETokenizer (from your code)
        device: "cpu" or "cuda:0" etc.
        max_seq_len: optional model context window (default: tries to read from model, else 2048)
        gen_batch_size: number of sequences generated in parallel per forward pass
        """
        super().__init__()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self.gen_batch_size = max(1, int(gen_batch_size))
        # try to infer max context length
        if max_seq_len is not None:
            self.max_seq_len = int(max_seq_len)
        else:
            self.max_seq_len = int(getattr(model, "max_seq_len", getattr(model, "seq_len", 2048)))

        # expose tokenizer for TemplateLM helpers
        self.tokenizer = tokenizer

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
        """
        Delegate to RustBPETokenizer.encode.
        `add_special_tokens` is handled as:
            - None: just encode(string) (no special handling)
            - False: encode without adding BOS
            - True: add BOS (prepend) — rarely used in harness, but provided
        """
        if add_special_tokens is None:
            # keep default behaviour (do not add BOS automatically)
            return self.tokenizer.encode(string)
        elif add_special_tokens:
            return self.tokenizer.encode(string, prepend=self.tokenizer.get_bos_token_id())
        else:
            return self.tokenizer.encode(string)

    def _left_pad_to_multiple(self, ids: list[int], multiple: int, pad_id: int = 0):
        """
        Возвращает (padded_tensor, pad_len)
        ids -- список токенов (int)
        """
        L = len(ids)
        pad_len = (multiple - (L % multiple)) % multiple
        if pad_len == 0:
            return torch.tensor(ids, dtype=torch.long, device=self.device), 0
        pad = torch.full((pad_len,), pad_id, dtype=torch.long, device=self.device)
        return torch.cat([pad, torch.tensor(ids, dtype=torch.long, device=self.device)], dim=0), pad_len

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Render messages with the shared SFT chat template (see ``chat_template.py``).

        lm-eval-harness calls this when ``apply_chat_template=True`` is passed
        (``lm_eval/evaluator.py`` resolves ``getattr(lm, "apply_chat_template", None)``).
        """
        from tokenizer.chat_template import render_chat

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
        pad_id = 0  # default pad token id (как в твоём generate). Поменяй если нужно.

        self.model.eval()
        with torch.no_grad():
            for (ctx_cont_pair, context_enc, continuation_enc) in tqdm(new_reqs, disable=disable_tqdm, desc="Loglikelihood", unit="req"):
                # compose whole sequence
                whole = list(context_enc) + list(continuation_enc)
                if len(continuation_enc) == 0:
                    results.append((0.0, 1))
                    continue

                input_ids = whole[:-1]   # модель должна получить всё, кроме последнего токена
                target_ids = whole[1:]   # таргеты сдвинуты на 1

                # left-pad до кратности 16, как в generate()
                input_tensor, pad_len = self._left_pad_to_multiple(input_ids, multiple=16, pad_id=pad_id)
                # build seqlens как в generate()
                seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)

                logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                if logits is None:
                    raise RuntimeError("Model.forward returned None for logits")
                if logits.ndim == 3:
                    logits2d = logits[0].float()
                else:
                    logits2d = logits.float()

                log_probs = torch.log_softmax(logits2d, dim=-1)  # shape (T_padded, V)

                context_len = len(context_enc)
                # без паддинга первый логит для continuation был context_len - 1
                first_logit_index = pad_len + (context_len - 1)

                total_logprob = 0.0
                is_greedy = True
                for i_rel, tok in enumerate(continuation_enc):
                    logit_idx = first_logit_index + i_rel
                    # индекс в target_ids (без учета паддинга)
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
    def loglikelihood_rolling(self, requests: List[Instance], disable_tqdm: bool = False) -> List[Tuple[float,int]]:
        """
        Chunked implementation:
        - toks includes BOS (we expect tokenizer.encode(text, prepend=bos) was used)
        - chunk_size = self.max_seq_len (max context length)
        - stride = chunk_size - 1
        Returns list of tuples (total_logprob, n_predicted_tokens)
        """
        outputs = []
        pad_id = getattr(self.tokenizer, "pad_token_id", 0)

        self.model.eval()
        with torch.no_grad():
            for req in tqdm(requests, disable=disable_tqdm, desc="Loglikelihood rolling", unit="doc"):
                text = req.args[0]
                bos = self.tokenizer.get_bos_token_id()
                toks = self.tokenizer.encode(text, prepend=bos)
                n = len(toks)
                if n <= 1:
                    outputs.append((0.0,))
                    continue

                chunk_size = int(self.max_seq_len)
                if chunk_size <= 1:
                    # fallback to naive per-token (shouldn't normally happen)
                    total_ll = 0.0
                    for k in range(1, n):
                        input_ids = toks[:k]
                        input_tensor, pad_len = self._left_pad_to_multiple(input_ids, multiple=16, pad_id=pad_id)
                        seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)
                        logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                        logits2d = logits[0].float() if logits.ndim == 3 else logits.float()
                        last_logp = torch.log_softmax(logits2d[-1, :], dim=-1)[toks[k]].item()
                        total_ll += float(last_logp)
                    outputs.append((float(total_ll), ))
                    continue

                stride = chunk_size - 1
                # compute chunk starts; ensure last chunk covers the tail (maximizes context for final tokens)
                starts = list(range(0, max(0, n - 1), stride))
                if len(starts) == 0 or starts[-1] < max(0, n - chunk_size):
                    # ensure final window covers the end
                    last_start = max(0, n - chunk_size)
                    if len(starts) == 0 or starts[-1] != last_start:
                        starts.append(last_start)

                predicted = [False] * n  # track which token indices (global) were already scored
                total_ll = 0.0
                n_pred = 0

                for s in starts:
                    e = min(s + chunk_size, n)  # exclusive
                    context = toks[s:e]  # length <= chunk_size
                    if len(context) <= 1:
                        continue
                    input_ids = context[:-1]
                    target_ids = context[1:]

                    # left-pad input_ids to multiple of 16 to satisfy model assertion
                    input_tensor, pad_len = self._left_pad_to_multiple(input_ids, multiple=16, pad_id=pad_id)
                    seqlens = torch.tensor([0, input_tensor.size(0)], dtype=torch.int32, device=self.device)

                    logits = self.model.forward(input_tensor, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                    if logits is None:
                        raise RuntimeError("Model returned no logits")
                    logits2d = logits[0].float() if logits.ndim == 3 else logits.float()
                    log_probs = torch.log_softmax(logits2d, dim=-1)

                    # for each predicted token in this window, add logprob if not already counted
                    for j, tgt in enumerate(target_ids):
                        global_tgt_idx = s + 1 + j  # global index in toks (since target corresponds to context[1+ j])
                        if predicted[global_tgt_idx]:
                            continue
                        logit_idx = pad_len + j  # position in logits2d corresponding to this prediction
                        if logit_idx < 0 or logit_idx >= log_probs.size(0):
                            # unexpected; skip
                            continue
                        lp = float(log_probs[logit_idx, int(tgt)].item())
                        total_ll += lp
                        n_pred += 1
                        predicted[global_tgt_idx] = True

                outputs.append((float(total_ll), ))
        print(outputs)
        return outputs



    # -------------------------
    # Generation
    # -------------------------
    @staticmethod
    def _top_k_top_p_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0) -> torch.Tensor:
        # same semantics as LegacyGPT.generate's helper
        logits = logits.clone()
        if top_k and top_k > 0:
            topk_vals, _ = torch.topk(logits, min(int(top_k), logits.size(-1)))
            logits[logits < topk_vals[-1]] = -float("inf")
        if top_p and top_p > 0.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cumulative_probs > top_p
            cutoff[0] = False
            logits[sorted_indices[cutoff]] = -float("inf")
        return logits

    @staticmethod
    def _slice_until(text: str, untils: Optional[List[str]]) -> str:
        if not untils:
            return text
        earliest_pos = None
        earliest_stop_len = 0
        for stop in untils:
            pos = text.find(stop)
            if pos != -1 and (earliest_pos is None or pos < earliest_pos):
                earliest_pos = pos
                earliest_stop_len = len(stop)
        if earliest_pos is not None:
            return text[: earliest_pos + earliest_stop_len]
        return text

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
        """
        Batched generation through the varlen forward (concatenated 1D input + seqlens).

        Semantics match the old per-sample model.generate path:
         - every sequence is left-padded to a multiple of 16 (model asserts T % 16 == 0)
         - same temperature / top_k / top_p / do_sample / EOS behavior
         - "until" strings are only used for early stopping; the final text is sliced
           identically to the old path (kept up to and including the first stop string)
        """
        n = len(contexts)
        if n == 0:
            return []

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
                    pad_len = (16 - (len(seq) % 16)) % 16
                    parts.append(
                        torch.tensor([pad_token_id] * pad_len + seq, dtype=torch.long, device=self.device)
                    )
                    seqlens.append(seqlens[-1] + pad_len + len(seq))
                input_ids = parts[0] if len(parts) == 1 else torch.cat(parts)
                seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device=self.device)
                # segment-local positions for the varlen batch (RoPE must restart per segment)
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
                    if temperature != 1.0:
                        last_logits = last_logits / max(temperature, 1e-8)

                    if repetition_penalty != 1.0:
                        prev_tokens = torch.unique(
                            torch.tensor(base[i] + gen_toks[i], dtype=torch.long, device=self.device)
                        )
                        prev_tokens = prev_tokens[prev_tokens < last_logits.size(0)]
                        if prev_tokens.numel() > 0:
                            logits_at_prev = last_logits[prev_tokens]
                            pos_mask = logits_at_prev > 0
                            if pos_mask.any():
                                last_logits[prev_tokens[pos_mask]] = logits_at_prev[pos_mask] / repetition_penalty
                            if (~pos_mask).any():
                                last_logits[prev_tokens[~pos_mask]] = logits_at_prev[~pos_mask] * repetition_penalty

                    if logit_bias and len(gen_toks[i]) >= min_new_tokens:
                        for token_id, bias in logit_bias.items():
                            if 0 <= token_id < last_logits.size(0):
                                last_logits[token_id] += bias

                    if (top_k and top_k > 0) or (top_p and top_p > 0.0):
                        filtered = self._top_k_top_p_filter(last_logits, top_k=top_k, top_p=top_p)
                    else:
                        filtered = last_logits

                    if do_sample:
                        probs = torch.softmax(filtered, dim=-1)
                        if torch.isinf(probs).all() or torch.isnan(probs).any() or probs.sum() == 0:
                            probs = torch.softmax(last_logits, dim=-1)
                        next_token_id = int(torch.multinomial(probs, num_samples=1).item())
                    else:
                        next_token_id = int(torch.argmax(filtered).item())

                    gen_toks[i].append(next_token_id)
                    if eos_token_id is not None and next_token_id == eos_token_id:
                        continue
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
        """
        Each request.args is (context: str, gen_kwargs: dict)
        This returns the *continuations* (strings) produced by the model (not including the context).

        Batched: requests are grouped by identical gen_kwargs and generated in chunks
        of gen_batch_size sequences per forward pass (varlen), instead of one at a time.
        Supports gen_kwargs keys similar to your model.generate: max_gen_toks / max_new_tokens,
        temperature, top_k, top_p, do_sample, eos_token_id, pad_token_id, until (list[str]).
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
            eos_token_id = gk.get("eos_token_id", self.tokenizer.get_bos_token_id())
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
        # include some fingerprint so caches differ by tokenizer/config;
        # chat-template requests must not collide with plain base-model caches
        try:
            name = f"rustbpe-vocab-{self.tokenizer.get_vocab_size()}"
        except Exception:
            name = "rustbpe"
        return name + "-chat"
