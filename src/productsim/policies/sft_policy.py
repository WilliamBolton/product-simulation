"""SFT policy: uses a locally fine-tuned LLM for action selection.

Supports mlx-lm (primary, Apple Silicon) and transformers (fallback).
Reuses the shared prompt builder and LLM policy's response parser.
"""

from __future__ import annotations

import json
import logging
from random import Random

from productsim.policies.base import BasePolicy
from productsim.policies.llm_policy import build_strategy_prompt
from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import (
    PlannedStep,
    StageGateDecision,
    State,
    StopCondition,
    StrategyAction,
)
from productsim.sim.action_registry import TEMPLATE_REGISTRY

logger = logging.getLogger("productsim")


class SFTPolicy(BasePolicy):
    """Policy using a locally fine-tuned model (mlx-lm or transformers)."""

    name = "sft"

    def __init__(
        self,
        model_path: str = "mlx-community/Llama-3.2-1B-Instruct-4bit",
        adapter_path: str | None = None,
        backend: str = "auto",
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> None:
        self._model_path = model_path
        self._adapter_path = adapter_path
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._backend = backend

        self._model = None
        self._tokenizer = None
        self._generate_fn = None

        self._load_model(backend)

    def _load_model(self, backend: str) -> None:
        """Load model with mlx-lm or transformers."""
        if backend == "auto":
            try:
                self._load_mlx()
                return
            except ImportError:
                logger.info("mlx-lm not available, trying transformers")
            try:
                self._load_transformers()
                return
            except ImportError:
                raise ImportError(
                    "Neither mlx-lm nor transformers is installed. "
                    "Install with: pip install 'productsim[sft-mlx]' or pip install 'productsim[sft-trl]'"
                )
        elif backend == "mlx":
            self._load_mlx()
        elif backend == "transformers":
            self._load_transformers()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _load_mlx(self) -> None:
        """Load with mlx-lm."""
        from mlx_lm import load, generate

        logger.info(f"Loading SFT model with mlx-lm: {self._model_path}")
        if self._adapter_path:
            self._model, self._tokenizer = load(
                self._model_path, adapter_path=self._adapter_path,
            )
        else:
            self._model, self._tokenizer = load(self._model_path)

        def gen_fn(prompt: str) -> str:
            messages = [
                {"role": "system", "content": "You are a product strategy expert. Output valid JSON only, no markdown or explanation."},
                {"role": "user", "content": prompt},
            ]
            formatted = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            return generate(
                self._model, self._tokenizer,
                prompt=formatted,
                max_tokens=self._max_tokens,
                temp=self._temperature,
            )

        self._generate_fn = gen_fn
        self._backend = "mlx"

    def _load_transformers(self) -> None:
        """Load with transformers + peft."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading SFT model with transformers: {self._model_path}")

        tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self._model_path,
            torch_dtype=torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )

        if self._adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self._adapter_path)

        model.eval()
        self._model = model
        self._tokenizer = tokenizer

        def gen_fn(prompt: str) -> str:
            messages = [
                {"role": "system", "content": "You are a product strategy expert. Output valid JSON only, no markdown or explanation."},
                {"role": "user", "content": prompt},
            ]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(formatted, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self._max_tokens,
                    temperature=self._temperature,
                    do_sample=self._temperature > 0,
                )
            # Decode only new tokens
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            return tokenizer.decode(new_tokens, skip_special_tokens=True)

        self._generate_fn = gen_fn
        self._backend = "transformers"

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        prompt = build_strategy_prompt(state, docs)
        raw = self._generate_fn(prompt)
        return self._parse_response(raw, state, docs)

    def _parse_response(
        self, raw: str, state: State, docs: list[Doc],
    ) -> StrategyAction:
        """Parse model output into StrategyAction. Reuses LLM policy parsing logic."""
        # Import LLMPolicy's parser inline to avoid circular dependencies
        from productsim.policies.llm_policy import LLMPolicy

        # Create a temporary instance just for parsing
        # (we only need the parse logic, not the OpenAI client)
        parser = LLMPolicy.__new__(LLMPolicy)
        return parser._parse_response(raw, state, docs)
