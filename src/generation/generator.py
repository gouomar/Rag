"""Answer a question with Qwen3, from the retrieved sources."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.files import read_source
from src.generation.prompt import build_messages, fit_snippets
from src.models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
CONTEXT_TOKENS = 2000  # tokens of source text given to the model
MAX_NEW_TOKENS = 256
NO_SOURCES = "No source matches this question, so it cannot be answered."


class Generator:
    """The Qwen model, on CPU."""

    def __init__(self, context_tokens: int = CONTEXT_TOKENS) -> None:
        """Load the model, downloading it the first time."""
        self.context_tokens = context_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, dtype="auto"
        ).eval()

    def answer(self, question: str, sources: list[MinimalSource]) -> str:
        """Return an answer based on the sources."""
        snippets = [
            f"[{source.file_path}]\n{read_source(source)}"
            for source in sources
        ]
        snippets = fit_snippets(
            snippets, self._count_tokens, self.context_tokens
        )
        return self.write(build_messages(question, snippets))

    def write(self, messages: list[dict[str, str]]) -> str:
        """Return what the model writes after these messages."""
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                # Always take the likeliest word: same question, same answer.
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        # The output starts with the prompt: keep only what comes after.
        written = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(written, skip_special_tokens=True)
        return str(text).strip()

    def _count_tokens(self, text: str) -> int:
        """Count the tokens of a text."""
        return len(self.tokenizer.encode(text))
