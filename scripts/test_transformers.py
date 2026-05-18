"""
Opt-in pytest smoke for loading and generating with Qwen 2.5 0.5B via Transformers.
"""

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
def test_transformers_qwen_generation_smoke() -> None:
    if os.environ.get("MONARCH_RUN_MODEL_SMOKE") != "1":
        pytest.skip(
            "set MONARCH_RUN_MODEL_SMOKE=1 to run heavyweight model smoke tests"
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model = model.to(device)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Solve the math problem step by step, "
                "then give the final numerical answer."
            ),
        },
        {"role": "user", "content": GSM8K_PROBLEM},
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    assert response
