from pathlib import Path

import pytest

from minispice import parse_file

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture
def example():
    return lambda name: parse_file(EXAMPLES / f"{name}.cir")
