import pytest

from outlines.templates import Template


def test_template_rejects_positional_arguments() -> None:
    prompt = Template.from_string("Hello, {{ name }}!")
    with pytest.raises(TypeError, match="passed by name"):
        prompt("World")
    assert prompt(name="World") == "Hello, World!"
