"""Opt-in pytest smoke for loading and generating with Qwen 2.5 0.5B via vLLM."""

from __future__ import annotations

import os

import pytest

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
GSM8K_PROBLEM = (
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
    "and bakes muffins for her friends every day with four. She sells the remainder "
    "at the farmers' market daily for $2 per fresh duck egg. How much in dollars "
    "does she make every day at the farmers' market?"
)


@pytest.mark.gpu
def test_vllm_qwen_generation_smoke() -> None:
    if os.environ.get("MONARCH_RUN_MODEL_SMOKE") != "1":
        pytest.skip(
            "set MONARCH_RUN_MODEL_SMOKE=1 to run heavyweight model smoke tests"
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["VLLM_USE_V1"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"

    vllm = pytest.importorskip("vllm")
    prompt = f"""<|im_start|>system
You are a helpful assistant. Solve the math problem step by step, then give the final numerical answer.<|im_end|>
<|im_start|>user
{GSM8K_PROBLEM}<|im_end|>
<|im_start|>assistant
"""

    llm = vllm.LLM(
        model=MODEL_NAME,
        trust_remote_code=True,
        dtype="float16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.3,
    )
    outputs = llm.generate(
        [prompt], vllm.SamplingParams(temperature=0.7, max_tokens=256)
    )
    assert outputs[0].outputs[0].text
