"""Local, quantized Horizon Labs prompt injection guard."""

from functools import cache
from math import log
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

_lock = Lock()
INJECTION_THRESHOLD = 0.95


@cache
def _load():
    def asset(name):
        return hf_hub_download(
            "Horizon-Labs/prompt-injection-guard-base",
            name,
            revision="ada120c45cc8b32ef3e692b84f9cb3810bb3ed89",
        )

    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    tokenizer.enable_truncation(max_length=1024, stride=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        asset("onnx/model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def is_injection(text: str) -> bool:
    with _lock:
        tokenizer, session = _load()
    tokens = tokenizer.encode(text)
    for window in (tokens, *tokens.overflowing):
        inputs = {
            "input_ids": np.asarray([window.ids], dtype=np.int64),
            "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
        }
        safe, injection = session.run(["logits"], inputs)[0][0]
        if not injection - safe < log(INJECTION_THRESHOLD / (1 - INJECTION_THRESHOLD)):
            return True
    return False
