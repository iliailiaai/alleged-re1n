import json
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import eval_print_all as ep  # noqa: E402


def sft_payload(name, step, tasks):
    ep_meta = {
        "mode": "checkpoint",
        "run_id": name,
        "argv": ["eval_instruct.py", "--step", str(step)] if step is not None else [],
        "checkpoint_meta": {"step": step} if step is not None else {},
    }
    return {"results": dict(tasks), "_entrypoint": ep_meta}


def test_extract_results_skips_non_results_keys():
    payload = sft_payload("m", 10, {"boolq": {"acc,none": 0.7}})
    assert ep.extract_results(payload) == {"boolq": {"acc,none": 0.7}}


def test_extract_checkpoint_step_from_argv_and_meta():
    assert ep.extract_checkpoint_step(sft_payload("m", 49000, {})) == 49000
    payload = sft_payload("m", 49000, {})
    payload["_entrypoint"]["argv"] = []
    assert ep.extract_checkpoint_step(payload) == 49000
    assert ep.extract_checkpoint_step(sft_payload("m", None, {})) is None


def test_extract_checkpoint_name_hf():
    payload = {
        "_entrypoint": {
            "mode": "hf",
            "model_args": "pretrained=Qwen/Qwen2.5-3B-Instruct,trust_remote_code=True",
        },
        "results": {},
    }
    assert ep.extract_checkpoint_name(payload) == "Qwen/Qwen2.5-3B-Instruct"


def test_metric_override_and_divisor():
    results = {"mtbench": {"score,none": 7.0}, "ifeval": {"prompt_level_strict_acc,none": 0.5}}
    assert ep.get_metric(results, "mtbench", "acc") == 7.0
    assert ep.get_metric(results, "ifeval", "acc") == 0.5
    assert ep.get_metric(results, "boolq", "acc") is None


def test_all_sft_and_avg_all_math():
    payload = sft_payload(
        "smoke",
        49000,
        {
            "boolq": {"acc,none": 0.7},
            "mtbench": {"score,none": 7.0},
            "ifeval": {"prompt_level_strict_acc,none": 0.5},
            "alpaca_eval_2": {"lc_win_rate,none": 0.6},
        },
    )
    results = ep.extract_results(payload)
    mv = {t: ep.get_metric(results, t, "acc") for t in sorted(results.keys())}

    assert mv["boolq"] == 0.7
    assert mv["mtbench"] == 7.0
    assert mv["ifeval"] == 0.5
    assert mv["alpaca_eval_2"] == 0.6

    ep.compute_aggregates(mv)
    assert mv["all_base"] == pytest.approx(0.7)
    assert mv["all_sft"] == pytest.approx((0.7 + 0.5 + 0.6) / 3)  # mtbench /10
    assert mv["avg_all"] == pytest.approx((0.7 + 0.7 + 0.5 + 0.6) / 4)


def test_main_renders_sft_table(tmp_path, capsys):
    payload = sft_payload(
        "smoke_model",
        49000,
        {
            "boolq": {"acc,none": 0.7},
            "mtbench": {"score,none": 7.0},
            "ifeval": {"prompt_level_strict_acc,none": 0.5},
            "alpaca_eval_2": {"lc_win_rate,none": 0.6},
        },
    )
    (tmp_path / "smoke.json").write_text(json.dumps(payload))

    sys.argv = ["eval_print_all.py", "--dir", str(tmp_path), "--sft"]
    ep.main()
    out = capsys.readouterr().out
    assert "smoke_model" in out
    assert "49k" in out
    assert "all_sft" in out
    assert "0.70" in out  # boolq / mtbench / alpaca
    assert "0.60" in out  # all_sft
    assert "0.62" in out  # avg_all
