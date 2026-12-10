# Nodecode

!!! Installation

    [Nodecode](https://nodecode.ai/docs/cyber) exposes an OpenAI-compatible API, so it works with Outlines via the `openai` library ([OpenAI-compatible models](./openai_compatible.md)). Install the optional dependencies with: `pip install "outlines[openai]"`.

    Create a Nodecode API key at [nodecode.ai/account/keys](https://nodecode.ai/account/keys) (keys start with `sk-nc-`) and set it as `NODECODE_API_KEY` (or pass it directly to `openai.OpenAI`). Nodecode is operated by Foresight Labs (EU, GDPR) with [memory-only zero data retention (ZDR)](https://nodecode.ai/zero-data-retention).

## Model Initialization

Create a model instance with `from_openai` using `base_url="https://api.nodecode.ai/v1"` and `nodecode-cyber-v1`:

```python
import os
import outlines
import openai

# Create the client
client = openai.OpenAI(
    base_url="https://api.nodecode.ai/v1",
    api_key=os.environ["NODECODE_API_KEY"],
)

# Create the model
model = outlines.from_openai(
    client,
    "nodecode-cyber-v1",
)
```

See the [Cyber v1 documentation](https://nodecode.ai/docs/cyber) for model IDs, limits, and endpoint details.

## Related Documentation

- [OpenAI](./openai.md): The original OpenAI API implementation
- [OpenAI compatible API](./openai_compatible.md): Details on how to use OpenAI-compatible APIs
