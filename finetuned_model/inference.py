"""CPU-compatible inference for Qwen2.5-1.5B-Instruct (Week 5 fine-tuned model).

This module extracts the inference pattern from the Week 5 QLoRA notebook.
Since no GPU is available, we load the model in float32 on CPU.
If an adapter checkpoint exists, it's loaded via PeftModel.

Note: CPU inference is slow (~30-60s per generation) but functional.
"""

import logging
import os

logger = logging.getLogger(__name__)

BASE_MODEL = os.getenv("FINETUNED_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "")  # empty = no adapter
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "150"))

_model = None
_tokenizer = None
_available = None  # None = not checked yet


def is_available() -> bool:
    """Check if torch and transformers are importable and LLM is not skipped."""
    global _available
    if _available is None:
        if os.getenv("SKIP_LLM", "").lower() in ("1", "true", "yes"):
            _available = False
            logger.info("LLM generation disabled via SKIP_LLM env var")
        else:
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
                _available = True
            except ImportError:
                _available = False
                logger.warning("torch/transformers not installed — LLM generation disabled")
    return _available


def load_model():
    """Load the base model (+ optional adapter) on CPU.
    
    Returns (model, tokenizer) tuple.
    """
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    if not is_available():
        raise RuntimeError("torch/transformers not installed")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading tokenizer: %s", BASE_MODEL)
    _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    logger.info("Loading model on CPU (float32): %s", BASE_MODEL)
    _model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    _model.config.use_cache = True
    _model.eval()

    # Load adapter if path is specified and exists
    if ADAPTER_PATH and os.path.isdir(ADAPTER_PATH):
        try:
            from peft import PeftModel
            logger.info("Loading LoRA adapter from: %s", ADAPTER_PATH)
            _model = PeftModel.from_pretrained(_model, ADAPTER_PATH)
            _model.eval()
        except ImportError:
            logger.warning("peft not installed — skipping adapter loading")
        except Exception:
            logger.warning("Failed to load adapter", exc_info=True)

    return _model, _tokenizer


def generate(prompt: str, max_new_tokens: int | None = None) -> str:
    """Generate a response using the Qwen model.
    
    Applies the model's chat template and performs greedy decoding.
    Extracted from Week 5 notebook's generate() function.
    """
    if max_new_tokens is None:
        max_new_tokens = MAX_NEW_TOKENS

    model, tokenizer = load_model()
    import torch

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def compute_perplexity(texts: list[str], max_len: int = 512) -> float:
    """Compute perplexity over a list of texts.
    
    Extracted from Week 5 notebook.
    """
    import torch
    model, tokenizer = load_model()
    model.eval()
    nlls, n_tokens = [], 0
    for t in texts:
        enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        nlls.append(out.loss.float() * enc["input_ids"].shape[1])
        n_tokens += enc["input_ids"].shape[1]
    return torch.exp(torch.stack(nlls).sum() / n_tokens).item()
