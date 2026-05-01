import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer_dir", type=Path)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo_dir / "superbpe"))

    from utils import construct_hf_tokenizer

    tokenizer_dir = args.tokenizer_dir.expanduser().resolve()
    construct_hf_tokenizer(tokenizer_dir)
    print(f"Saved HuggingFace tokenizer to {tokenizer_dir}")


if __name__ == "__main__":
    main()
