"""Cut text into words, the same way for chunks and for questions."""

import re


def tokenize(text: str) -> list[str]:
    """Cut a text into lowercase words, splitting code names.

    Why: a question says "block pool" where the code says BlockPool.
    The whole name is kept too, for questions that quote it exactly.

    >>> tokenize("How to load_model?")
    ['how', 'to', 'load', 'model', 'load_model']
    >>> tokenize("BlockPool")
    ['block', 'pool', 'blockpool']
    >>> tokenize("AsyncLLMEngine")
    ['async', 'llm', 'engine', 'asyncllmengine']
    """
    words = []
    for name in re.findall(r"[A-Za-z0-9_]+", text):
        # Small letter then capital: BlockPool -> Block Pool.
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
        # End of an acronym: LLMEngine -> LLM Engine.
        spaced = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", spaced)
        parts = spaced.replace("_", " ").lower().split()
        words.extend(parts)
        if len(parts) > 1:
            words.append(name.lower())
    return words
