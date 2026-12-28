"""A tiny corpus shared by the tests. No test downloads a model."""

from pathlib import Path

import pytest


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    """Three useful files and one that must be ignored."""
    folder = tmp_path / "raw"
    (folder / "docs").mkdir(parents=True)
    (folder / "pool.py").write_bytes(
        "# café\r\nclass BlockPool:\r\n    size = 3\r\n".encode()
    )
    (folder / "docs" / "lora.md").write_text("# LoRA\nLoad an adapter.\n")
    (folder / "docs" / "gpu.md").write_text("# Memory\nLimit the GPU use.\n")
    (folder / "photo.png").write_bytes(b"\x89PNG")
    return folder
