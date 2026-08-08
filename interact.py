#!/usr/bin/env python3
"""One-shot chat with a trained checkpoint (no conversation context).

Each `Input:` is encoded on its own and the model generates one answer.

Usage examples:
  python chat.py --checkpoint d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100 --step 195000
  python chat.py --checkpoint ... --step 195000 --examples        # run the generate.ipynb examples
  python chat.py --checkpoint ... --step 195000 --gpu 7 --temperature 0.6 --max-new-tokens 300
  python chat.py --checkpoint ... --step 195000 --instruct                                          # SFT chat mode (chat template)
"""
import argparse
import os
import sys
from pathlib import Path

# GPU must be selected before torch is imported.
REPO = str(Path(__file__).resolve().parent)
sys.path.insert(0, REPO)

parser = argparse.ArgumentParser(description="One-shot chat with a checkpoint (no context)")
parser.add_argument("--checkpoint", required=True, help="checkpoint dirname under base_checkpoints/")
parser.add_argument("--step", type=int, required=True, help="checkpoint step (e.g. 195000)")
parser.add_argument("--tokenizer", default="pretrained", help="tokenizer source (default: r50k_base)")
parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES (set before torch import)")
parser.add_argument("--device", default="cuda:0", help="torch device for the model")
parser.add_argument("--examples", action="store_true", help="run the generate.ipynb examples and print answers")
parser.add_argument("--instruct", action="store_true", help="instruct mode: wrap the input in the SFT chat template (see chat_template.py)")
parser.add_argument("--max-new-tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.5)
parser.add_argument("--top-k", type=int, default=50)
parser.add_argument("--top-p", type=float, default=0.9)
parser.add_argument("--repetition-penalty", type=float, default=1.1)
parser.add_argument("--seed", type=int, default=None, help="torch seed (default: no seeding)")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import torch

from load_moe_et import load_model
from common import replay_yarn_to_final
from tokenizer import get_tokenizer

torch.set_float32_matmul_precision("high")

if args.seed is not None:
    torch.manual_seed(args.seed)


def build_generate_kwargs(tokenizer, overrides=None):
    kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        do_sample=True,
        device=args.device,
    )
    if tokenizer.get_vocab_size() > 50256:
        kwargs["eos_token_id"] = 50256
    else:
        kwargs["eos_token_id"] = None
    if overrides:
        kwargs.update(overrides)
    return kwargs


def answer(model, tokenizer, prompt: str, generate_kwargs, instruct=False) -> str:
    start = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)
    out = model.generate(start, **generate_kwargs)
    gen = out[len(start):].tolist()
    if instruct:
        # stop at the assistant reply terminator, if the model emitted it
        end = tokenizer.encode_special("<|assistant_end|>")
        try:
            gen = gen[: gen.index(end)]
        except ValueError:
            pass
    return tokenizer.decode(gen)


def render_instruct_prompt(text: str) -> str:
    from chat_template import render_chat
    return render_chat([{"role": "user", "content": text}], add_generation_prompt=True, include_bos=True)


def main():
    print(f"Loading checkpoint {args.checkpoint} step {args.step} ...")
    model = load_model(args.step, args.checkpoint)
    replay_yarn_to_final(model)
    model = model.to(args.device)
    model.eval()
    tokenizer = get_tokenizer(args.tokenizer)
    print(f"tokenizer vocab: {tokenizer.get_vocab_size()}")

    if args.examples:
        examples = [
            ("Hi, people, I am", {"temperature": 0.6}),
            ("Me: Hello! \n Friend: Hi! I am good) How are you doing today? \n Me: Thanks, I m fine. Which color is the sky?\n Friend:", {"temperature": 0.5}),
            ("Me: Hello! \n Friend: Hi! I am good) How are you doing today? \n Me: Thanks, I m fine. What is the computer?\n Friend:", {"temperature": 0.5}),
            ("Me: Hello! \n Friend: Hi! I am good) How are you doing today? \n Me: Thanks, I m fine. What do you think about the weather?\n Friend: It's raining and it's hot outside so we're going to have a picnic in our backyard tomorrow. Let'go tomorrow with me? \n Me: Oh, sure, good ida! But what about some grill? /n Friend:", {"temperature": 0.5}),
            ("Question: What is the capital of Germany?\nAnswer: Berlin\nQuestion: What is the capital of France?\nAnswer:", {"temperature": 0.5}),
            ("Question: What is the capital of Germany? Give a some summary about this city. \n Answer: The capital of Germany is Berlin. It is the country's largest city and functions as the political hub and seat of government, housing the German Bundestag at the historic Reichstag building. \n Question: What is the capital of Italy? Give a some summary about this city. \n Answer:", {"temperature": 0.5}),
        ]
        for i, (prompt, overrides) in enumerate(examples, start=1):
            gen_kwargs = build_generate_kwargs(tokenizer, overrides)
            if args.instruct:
                prompt = render_instruct_prompt(prompt)
            print(f"\n--- Example {i} ---")
            print(f"Input: {prompt!r}")
            print(f"Answer: {answer(model, tokenizer, prompt, gen_kwargs, instruct=args.instruct)}")
        return

    gen_kwargs = build_generate_kwargs(tokenizer)
    if args.instruct:
        print("Instruct mode: input is wrapped in the SFT chat template.")
    print("Type messages, Ctrl-C / Ctrl-D to exit.\n")
    while True:
        try:
            prompt = input("Input: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        prompt = prompt.strip()
        if not prompt:
            continue
        if args.instruct:
            prompt = render_instruct_prompt(prompt)
        print(f"Answer: {answer(model, tokenizer, prompt, gen_kwargs, instruct=args.instruct)}")


if __name__ == "__main__":
    main()
