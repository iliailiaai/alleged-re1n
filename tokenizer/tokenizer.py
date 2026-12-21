"""
BPE Tokenizer in the style of GPT-4.

Two implementations are available:
1) HuggingFace Tokenizer that can do both training and inference but is really confusing
2) Our own RustBPE Tokenizer for training and tiktoken for efficient inference
"""

import copy
import json
import os
import re
from functools import lru_cache

REQUIRED_SPECIAL_TOKENS = [
    # every document begins with the Beginning of Sequence (BOS) token that delimits documents
    "<|bos|>",
    # explicit padding token for eval/generation utilities that want a real pad id
    "<|pad|>",
    # tokens below are only used during finetuning to render Conversations into token ids
    "<|system_start|>", # system messages
    "<|system_end|>",
    "<|user_start|>", # user messages
    "<|user_end|>",
    "<|assistant_start|>", # assistant messages
    "<|assistant_end|>",
    "<|think_start|>", # reasoning traces
    "<|think_end|>",
    "<think>", # common raw reasoning trace markers in public SFT data
    "</think>",
    "<tool_call>", # common raw tool-call markers inside assistant messages
    "</tool_call>",
    "<|tool_start|>", # tool messages / tool results
    "<|tool_end|>",
    "<|code_start|>", # code blocks / code tool calls
    "<|code_end|>",
    "<|python_start|>", # assistant invokes python REPL tool
    "<|python_end|>",
    "<|output_start|>", # python REPL outputs back to assistant
    "<|output_end|>",
]

SPECIAL_TOKEN_PAD_MULTIPLE = 8

def _pad_special_tokens(tokens, multiple=SPECIAL_TOKEN_PAD_MULTIPLE):
    tokens = list(tokens)
    pad_count = (-len(tokens)) % multiple
    tokens.extend(f"<|reserved_special_{i}|>" for i in range(pad_count))
    return tokens

# Keep all real special tokens before reserved padding tokens so any later
# vocab-size rounding/truncation keeps the role/tool/reasoning tokens intact.
SPECIAL_TOKENS = _pad_special_tokens(REQUIRED_SPECIAL_TOKENS)
RESERVED_SPECIAL_PATTERN = re.compile(r"^<\|reserved_special_\d+\|>$")

def _is_reserved_special(token):
    return bool(RESERVED_SPECIAL_PATTERN.fullmatch(token))

def _added_token_entry(content, token_id):
    return {
        "id": token_id,
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    }

def _max_token_id(tokenizer_json):
    ids = list(tokenizer_json.get("model", {}).get("vocab", {}).values())
    ids.extend(token.get("id", -1) for token in tokenizer_json.get("added_tokens", []))
    return max(ids, default=-1)

def _upsert_added_token(added_tokens, content, token_id):
    kept = [
        token for token in added_tokens
        if token.get("content") != content and token.get("id") != token_id
    ]
    kept.append(_added_token_entry(content, token_id))
    kept.sort(key=lambda token: token["id"])
    return kept

def ensure_tokenizer_json_special_tokens(tokenizer_json_path, pad_multiple=SPECIAL_TOKEN_PAD_MULTIPLE):
    """
    Materialize required special tokens in tokenizer.json while preserving a
    vocab size divisible by pad_multiple.

    If the tokenizer was already padded with trailing <|reserved_special_N|>
    tokens, those ids are reused for real special tokens. Otherwise we append
    the missing specials and then append only as many reserved tokens as needed
    to reach the next multiple.
    """
    tokenizer_json_path = os.fspath(tokenizer_json_path)
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        tokenizer_json = json.load(f)

    model = tokenizer_json.setdefault("model", {})
    vocab = model.setdefault("vocab", {})
    added_tokens = tokenizer_json.setdefault("added_tokens", [])

    id_to_vocab_token = {int(token_id): token for token, token_id in vocab.items()}
    added_by_content = {token.get("content"): token for token in added_tokens}
    existing_tokens = set(vocab) | set(added_by_content)

    reserved_ids = sorted(
        token_id for token_id, token in id_to_vocab_token.items()
        if _is_reserved_special(token)
    )
    next_id = _max_token_id(tokenizer_json) + 1
    changed = False

    def assign_token(content, *, reuse_reserved=True):
        nonlocal next_id, added_tokens, changed
        if content in existing_tokens:
            token_id = vocab.get(content)
            if token_id is None:
                token_id = added_by_content[content]["id"]
            token_id = int(token_id)
            desired_entry = _added_token_entry(content, token_id)
            if added_by_content.get(content) != desired_entry:
                added_tokens = _upsert_added_token(added_tokens, content, token_id)
                added_by_content[content] = desired_entry
                changed = True
            return token_id

        old_token = None
        if reuse_reserved and reserved_ids:
            token_id = reserved_ids.pop(0)
            old_token = id_to_vocab_token.get(token_id)
            if old_token in vocab:
                del vocab[old_token]
            vocab[content] = token_id
        else:
            token_id = next_id
            next_id += 1
            vocab[content] = token_id

        existing_tokens.add(content)
        id_to_vocab_token[token_id] = content
        added_tokens = [
            token for token in added_tokens
            if token.get("id") != token_id and token.get("content") != old_token
        ]
        added_tokens = _upsert_added_token(added_tokens, content, token_id)
        added_by_content[content] = _added_token_entry(content, token_id)
        changed = True
        return token_id

    for token in REQUIRED_SPECIAL_TOKENS:
        assign_token(token, reuse_reserved=True)

    while (_max_token_id({"model": {"vocab": vocab}, "added_tokens": added_tokens}) + 1) % pad_multiple != 0:
        index = 0
        while True:
            reserved = f"<|reserved_special_{index}|>"
            index += 1
            if reserved not in existing_tokens:
                break
        assign_token(reserved, reuse_reserved=False)

    tokenizer_json["added_tokens"] = sorted(added_tokens, key=lambda token: token["id"])

    if changed:
        tmp_path = f"{tokenizer_json_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(tokenizer_json, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, tokenizer_json_path)
    return changed

# NOTE: this split pattern deviates from GPT-4 in that we use \p{N}{1,2} instead of \p{N}{1,3}
# I did this because I didn't want to "waste" too many tokens on numbers for smaller vocab sizes.
# I haven't validated that this is actually a good idea, TODO.
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

# -----------------------------------------------------------------------------
# Generic GPT-4-style tokenizer based on HuggingFace Tokenizer
from tokenizers import Regex, decoders, pre_tokenizers
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer


class HuggingFaceTokenizer:
    """Light wrapper around HuggingFace Tokenizer for some utilities"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, hf_path):
        # init from a HuggingFace pretrained tokenizer (e.g. "gpt2")
        tokenizer = HFTokenizer.from_pretrained(hf_path)
        return cls(tokenizer)

    @classmethod
    def from_directory(cls, tokenizer_dir):
        # init from a local directory on disk (e.g. "out/tokenizer")
        tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")
        ensure_tokenizer_json_special_tokens(tokenizer_path)
        tokenizer = HFTokenizer.from_file(tokenizer_path)
        if tokenizer.decoder is None:
            tokenizer.decoder = decoders.ByteLevel()
        return cls(tokenizer)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        # train from an iterator of text
        # Configure the HuggingFace Tokenizer
        tokenizer = HFTokenizer(BPE(
            byte_fallback=True, # needed!
            unk_token=None,
            fuse_unk=False,
        ))
        # Normalizer: None
        tokenizer.normalizer = None
        # Pre-tokenizer: GPT-4 style
        # the regex pattern used by GPT-4 to split text into groups before BPE
        # NOTE: The pattern was changed from \p{N}{1,3} to \p{N}{1,2} because I suspect it is harmful to
        # very small models and smaller vocab sizes, because it is a little bit wasteful in the token space.
        # (but I haven't validated this! TODO)
        gpt4_split_regex = Regex(SPLIT_PATTERN) # huggingface demands that you wrap it in Regex!!
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern=gpt4_split_regex, behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        ])
        # Decoder: ByteLevel (it pairs together with the ByteLevel pre-tokenizer)
        tokenizer.decoder = decoders.ByteLevel()
        # Post-processor: None
        tokenizer.post_processor = None
        # Trainer: BPE
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            show_progress=True,
            min_frequency=0, # no minimum frequency
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=SPECIAL_TOKENS,
        )
        # Kick off the training
        tokenizer.train_from_iterator(text_iterator, trainer)
        return cls(tokenizer)

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def get_special_tokens(self):
        special_tokens_map = self.tokenizer.get_added_tokens_decoder()
        special_tokens = [w.content for w in special_tokens_map.values()]
        return special_tokens

    def id_to_token(self, id):
        return self.tokenizer.id_to_token(id)

    def _encode_one(self, text, prepend=None, append=None):
        # encode a single string
        # prepend/append can be either a string of a special token or a token id directly.
        assert isinstance(text, str)
        ids = []
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
            ids.append(prepend_id)
        ids.extend(self.tokenizer.encode(text, add_special_tokens=False).ids)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)
            ids.append(append_id)
        return ids

    def encode_special(self, text):
        # encode a single special token via exact match
        return self.tokenizer.token_to_id(text)

    def get_bos_token_id(self):
        bos = self.encode_special("<|bos|>")
        return bos

    def get_pad_token_id(self):
        pad = self.encode_special("<|pad|>")
        return self.get_bos_token_id() if pad is None else pad

    def encode(self, text, prepend=None, append=None, num_threads=None):
        if isinstance(text, str):
            return self._encode_one(text, prepend=prepend, append=append)
        elif isinstance(text, list):
            encodings = self.tokenizer.encode_batch(text, add_special_tokens=False)
            ids = []
            for encoding in encodings:
                ids_row = encoding.ids
                if prepend is not None:
                    prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
                    ids_row.insert(0, prepend_id)
                if append is not None:
                    append_id = append if isinstance(append, int) else self.encode_special(append)
                    ids_row.append(append_id)
                ids.append(ids_row)
            return ids
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def save(self, tokenizer_dir):
        # save the tokenizer to disk
        os.makedirs(tokenizer_dir, exist_ok=True)
        tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")
        self.tokenizer.save(tokenizer_path)
        print(f"Saved tokenizer to {tokenizer_path}")

# -----------------------------------------------------------------------------
# Tokenizer based on rustbpe + tiktoken combo
import pickle

import tiktoken

try:
    import rustbpe
except ImportError:  # Inference with a pretrained tiktoken tokenizer does not need it.
    rustbpe = None

def _extend_tiktoken_special_tokens(enc, skip_tokens=(), pad_multiple=SPECIAL_TOKEN_PAD_MULTIPLE):
    mergeable_ranks = dict(enc._mergeable_ranks)
    special_tokens = dict(enc._special_tokens)
    skip_tokens = set(skip_tokens)
    reserved_slots = sorted(
        (token_id, token)
        for token, token_id in special_tokens.items()
        if _is_reserved_special(token)
    )

    def next_free_id():
        return max(
            list(mergeable_ranks.values()) + list(special_tokens.values()),
            default=-1,
        ) + 1

    for token in REQUIRED_SPECIAL_TOKENS:
        if token in skip_tokens or token in special_tokens:
            continue
        if reserved_slots:
            token_id, old_token = reserved_slots.pop(0)
            del special_tokens[old_token]
        else:
            token_id = next_free_id()
        special_tokens[token] = token_id

    reserved_idx = 0
    while next_free_id() % pad_multiple != 0:
        token = f"<|reserved_special_{reserved_idx}|>"
        reserved_idx += 1
        if token in special_tokens or token in skip_tokens:
            continue
        special_tokens[token] = next_free_id()

    return tiktoken.Encoding(
        name=f"{enc.name}_with_alleged_specials",
        pat_str=enc._pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )

class RustBPETokenizer:
    """Light wrapper around tiktoken (for efficient inference) but train with rustbpe"""

    def __init__(self, enc, bos_token, special_token_aliases=None):
        self.enc = enc
        self.special_token_aliases = special_token_aliases or {}
        self.bos_token_id = self.encode_special(bos_token)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        # 1) train using rustbpe
        if rustbpe is None:
            raise ImportError("rustbpe is required to train a RustBPETokenizer")
        tokenizer = rustbpe.Tokenizer()
        # the special tokens are inserted later in __init__, we don't train them here
        vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
        assert vocab_size_no_special >= 256, f"vocab_size_no_special must be at least 256, got {vocab_size_no_special}"
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        # 2) construct the associated tiktoken encoding for inference
        pattern = tokenizer.get_pattern()
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks, # dict[bytes, int] (token bytes -> merge priority rank)
            special_tokens=special_tokens, # dict[str, int] (special token name -> token id)
        )
        return cls(enc, "<|bos|>")

    @classmethod
    def from_directory(cls, tokenizer_dir):
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
        enc = _extend_tiktoken_special_tokens(enc)
        return cls(enc, "<|bos|>")

    @classmethod
    def from_pretrained(cls, tiktoken_name):
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken calls the special document delimiter token "<|endoftext|>"
        # yes this is confusing because this token is almost always PREPENDED to the beginning of the document
        # it most often is used to signal the start of a new sequence to the LLM during inference etc.
        # so in nanoChat we always use "<|bos|>" short for "beginning of sequence", but historically it is often called "<|endoftext|>".
        enc = _extend_tiktoken_special_tokens(enc, skip_tokens={"<|bos|>"})
        endoftext = enc.encode_single_token("<|endoftext|>")
        return cls(enc, "<|endoftext|>", special_token_aliases={"<|bos|>": endoftext})

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, id):
        return self.enc.decode([id])

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        if text in self.special_token_aliases:
            return self.special_token_aliases[text]
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def get_pad_token_id(self):
        try:
            return self.encode_special("<|pad|>")
        except KeyError:
            return self.get_bos_token_id()

    def encode(self, text, prepend=None, append=None, num_threads=8):
        # text can be either a string or a list of strings

        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)

        if isinstance(text, str):
            ids = self.enc.encode(text, allowed_special="all")
            if prepend is not None:
                ids.insert(0, prepend_id) # TODO: slightly inefficient here? :( hmm
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            ids = self.enc.encode_batch(text, num_threads=num_threads, allowed_special="all")
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id) # TODO: same
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.enc.decode(ids)

    def save(self, tokenizer_dir):
        # save the encoding object to disk
        os.makedirs(tokenizer_dir, exist_ok=True)
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(self.enc, f)
        print(f"Saved tokenizer encoding to {pickle_path}")

    def render_conversation(self, conversation, max_tokens=2048):
        """
        Tokenize a single Chat conversation (which we call a "doc" or "document" here).
        Returns:
        - ids: list[int] is a list of token ids of this rendered conversation
        - mask: list[int] of same length, mask = 1 for tokens that the Assistant is expected to train on.
        """
        # ids, masks that we will return and a helper function to help build them up.
        ids, mask = [], []
        def add_tokens(token_ids, mask_val):
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            ids.extend(token_ids)
            mask.extend([mask_val] * len(token_ids))

        messages = conversation["messages"]
        assert len(messages) >= 1, f"Conversation has less than 1 message: {messages}"

        # fetch all the special tokens we need
        bos = self.get_bos_token_id()
        system_start, system_end = self.encode_special("<|system_start|>"), self.encode_special("<|system_end|>")
        user_start, user_end = self.encode_special("<|user_start|>"), self.encode_special("<|user_end|>")
        assistant_start, assistant_end = self.encode_special("<|assistant_start|>"), self.encode_special("<|assistant_end|>")
        think_start, think_end = self.encode_special("<|think_start|>"), self.encode_special("<|think_end|>")
        tool_start, tool_end = self.encode_special("<|tool_start|>"), self.encode_special("<|tool_end|>")
        code_start, code_end = self.encode_special("<|code_start|>"), self.encode_special("<|code_end|>")
        python_start, python_end = self.encode_special("<|python_start|>"), self.encode_special("<|python_end|>")
        output_start, output_end = self.encode_special("<|output_start|>"), self.encode_special("<|output_end|>")

        # now we can tokenize the conversation
        add_tokens(bos, 0)
        seen_dialogue_role = None
        for i, message in enumerate(messages):

            # content can be either a simple string or a list of parts (e.g. containing tool calls)
            content = message["content"]

            if message["role"] == "system":
                assert isinstance(content, str), "System messages are simply expected to be strings"
                value_ids = self.encode(content)
                add_tokens(system_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(system_end, 0)
            elif message["role"] == "user":
                assert isinstance(content, str), "User messages are simply expected to be strings"
                assert seen_dialogue_role in [None, "assistant", "tool"], f"Unexpected user message at {i}"
                seen_dialogue_role = "user"
                value_ids = self.encode(content)
                add_tokens(user_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(user_end, 0)
            elif message["role"] == "assistant":
                assert seen_dialogue_role in [None, "user", "tool"], f"Unexpected assistant message at {i}"
                seen_dialogue_role = "assistant"
                add_tokens(assistant_start, 0)
                if isinstance(content, str):
                    # simple string => simply add the tokens
                    value_ids = self.encode(content)
                    add_tokens(value_ids, 1)
                elif isinstance(content, list):
                    for part in content:
                        value_ids = self.encode(part["text"])
                        if part["type"] == "text":
                            # string part => simply add the tokens
                            add_tokens(value_ids, 1)
                        elif part["type"] == "think":
                            add_tokens(think_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(think_end, 1)
                        elif part["type"] == "code":
                            add_tokens(code_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(code_end, 1)
                        elif part["type"] == "python":
                            # python tool call => add the tokens inside <|python_start|> and <|python_end|>
                            add_tokens(python_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(python_end, 1)
                        elif part["type"] == "python_output":
                            # python output => add the tokens inside <|output_start|> and <|output_end|>
                            # none of these tokens are supervised because the tokens come from Python at test time
                            add_tokens(output_start, 0)
                            add_tokens(value_ids, 0)
                            add_tokens(output_end, 0)
                        else:
                            raise ValueError(f"Unknown part type: {part['type']}")
                else:
                    raise ValueError(f"Unknown content type: {type(content)}")
                add_tokens(assistant_end, 1)
            elif message["role"] == "tool":
                assert isinstance(content, str), "Tool messages are simply expected to be strings"
                seen_dialogue_role = "tool"
                value_ids = self.encode(content)
                add_tokens(tool_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(tool_end, 0)
            else:
                raise ValueError(f"Unknown role: {message['role']}")

        # truncate to max_tokens tokens MAX (helps prevent OOMs)
        ids = ids[:max_tokens]
        mask = mask[:max_tokens]
        return ids, mask

    def visualize_tokenization(self, ids, mask, with_token_id=False):
        """Small helper function useful in debugging: visualize the tokenization of render_conversation"""
        RED = '\033[91m'
        GREEN = '\033[92m'
        RESET = '\033[0m'
        GRAY = '\033[90m'
        tokens = []
        for i, (token_id, mask_val) in enumerate(zip(ids, mask)):
            token_str = self.decode([token_id])
            color = GREEN if mask_val == 1 else RED
            tokens.append(f"{color}{token_str}{RESET}")
            if with_token_id:
                tokens.append(f"{GRAY}({token_id}){RESET}")
        return '|'.join(tokens)

    def render_for_completion(self, conversation):
        """
        Used during Reinforcement Learning. In that setting, we want to
        render the conversation priming the Assistant for a completion.
        Unlike the Chat SFT case, we don't need to return the mask.
        """
        # We have some surgery to do: we need to pop the last message (of the Assistant)
        conversation = copy.deepcopy(conversation) # avoid mutating the original
        messages = conversation["messages"]
        assert messages[-1]["role"] == "assistant", "Last message must be from the Assistant"
        messages.pop() # remove the last message (of the Assistant) inplace

        # Now tokenize the conversation
        ids, mask = self.render_conversation(conversation)

        # Finally, to prime the Assistant for a completion, append the Assistant start token
        assistant_start = self.encode_special("<|assistant_start|>")
        ids.append(assistant_start)
        return ids


def _resolve_tokenizer_dir(from_):
    tokenizer_dir = os.path.abspath(os.path.expanduser(os.fspath(from_)))
    if not os.path.isdir(tokenizer_dir):
        raise FileNotFoundError(
            f"Tokenizer directory was not found for tokenizer_from={from_!r}: {tokenizer_dir}"
        )
    return tokenizer_dir

def get_tokenizer(from_):
    if from_ == "pretrained":
        return RustBPETokenizer.from_pretrained("r50k_base")

    tokenizer_dir = _resolve_tokenizer_dir(from_)
    if os.path.exists(os.path.join(tokenizer_dir, "tokenizer.pkl")):
        return RustBPETokenizer.from_directory(tokenizer_dir)
    if not os.path.exists(os.path.join(tokenizer_dir, "tokenizer.json")):
        raise FileNotFoundError(
            f"Expected tokenizer.pkl or tokenizer.json in tokenizer_from={from_!r}: {tokenizer_dir}"
        )
    return HuggingFaceTokenizer.from_directory(tokenizer_dir)

def get_token_bytes(device="cpu"):
    import torch

    from training.runtime import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
    assert os.path.exists(token_bytes_path), f"Token bytes not found at {token_bytes_path}? It gets written by tok_train.py"
    with open(token_bytes_path, "rb") as f:
        token_bytes = torch.load(f, map_location=device)
    return token_bytes
