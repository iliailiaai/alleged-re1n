import sys
sys.path.append("/teamspace/studios/this_studio/lmeh")
from typing import List, Tuple, Optional
import torch
import math
from lm_eval.api.model import TemplateLM  # TemplateLM реализует общую логику token handling
from lm_eval.api.instance import Instance
import logging

logger = logging.getLogger(__name__)


class EvalLM(TemplateLM):
    """
    LM wrapper for the custom GPT model + RustBPETokenizer from your repo.

    Usage:
        lm = MyCustomLM(model=model, tokenizer=tokenizer, device="cuda:0", max_seq_len=2048)
    """

    def __init__(self, model, tokenizer, device: str = "cpu", max_seq_len: Optional[int] = None):
        """
        model: pytorch nn.Module instance (the GPT class instance)
        tokenizer: instance of RustBPETokenizer (from your code)
        device: "cpu" or "cuda:0" etc.
        max_seq_len: optional model context window (default: tries to read from model, else 2048)
        """
        super().__init__()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self._device = torch.device(device)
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
            for (ctx_cont_pair, context_enc, continuation_enc) in new_reqs:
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
            for req in requests:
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
    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False) -> List[str]:
        """
        Each request.args is (context: str, gen_kwargs: dict)
        This returns the *continuations* (strings) produced by the model (not including the context).
        Supports gen_kwargs keys similar to your model.generate: max_gen_toks / max_new_tokens, temperature, top_k, top_p, do_sample, eos_token_id, pad_token_id, until (list[str])
        """
        outputs = []
        self.model.eval()
        for req in requests:
            context, gen_kwargs = req.args
            gen_kwargs = {} if gen_kwargs is None else dict(gen_kwargs)

            # encode context (no BOS prefix by default: user code used tokenizer.encode(uinput))
            context_ids = self.tokenizer.encode(context)

            # map kwargs to model.generate params
            max_new_tokens = gen_kwargs.get("max_gen_toks", gen_kwargs.get("max_new_tokens", 128))
            temperature = gen_kwargs.get("temperature", 0.6)
            top_k = gen_kwargs.get("top_k", 40)
            top_p = gen_kwargs.get("top_p", 0.9)
            do_sample = gen_kwargs.get("do_sample", False)
            eos_token_id = gen_kwargs.get("eos_token_id", self.tokenizer.get_bos_token_id())
            pad_token_id = gen_kwargs.get("pad_token_id", 0)

            # build input tensor
            input_tensor = torch.tensor(context_ids, dtype=torch.long, device=self.device)

            # call model.generate (it returns full sequence = input + generated)
            with torch.no_grad():
                seq = self.model.generate(
                    input_tensor,
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    eos_token_id=int(eos_token_id) if eos_token_id is not None else None,
                    pad_token_id=int(pad_token_id),
                    do_sample=bool(do_sample),
                    device=self.device,
                )

            # seq is 1D tensor of token ids (input + generated)
            seq_list = seq.tolist()
            generated_ids = seq_list[len(context_ids):]  # only the newly generated tokens
            generated_text = self.tokenizer.decode(generated_ids)

            # support stopping sequences: gen_kwargs.get("until") is list of strings
            untils = gen_kwargs.get("until", gen_kwargs.get("stop", None))
            if untils:
                if isinstance(untils, str):
                    untils = [untils]
                # find earliest occurrence of any stop string in generated_text
                earliest_pos = None
                earliest_stop_len = 0
                for stop in untils:
                    pos = generated_text.find(stop)
                    if pos != -1:
                        if earliest_pos is None or pos < earliest_pos:
                            earliest_pos = pos
                            earliest_stop_len = len(stop)
                if earliest_pos is not None:
                    # slice up through the end of the stop token
                    generated_text = generated_text[: earliest_pos + earliest_stop_len]

            outputs.append(generated_text)

        return outputs

    # for caching / reproducibility
    @property
    def tokenizer_name(self) -> str:
        # include some fingerprint so caches differ by tokenizer/config
        try:
            name = f"rustbpe-vocab-{self.tokenizer.get_vocab_size()}"
        except Exception:
            name = "rustbpe"
        return name
