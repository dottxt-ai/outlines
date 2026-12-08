# Inference.net

!!! Installation

    [Inference.net](https://inference.net/docs) provides an OpenAI-compatible API, so it is [interoperable](./openai_compatible.md) with Outlines using the `openai` library. Install the optional `OpenAI` dependencies with: `pip install "outlines[openai]"`.

    You also need an Inference.net API key. You can create one at [inference.net/dashboard/api-keys](https://inference.net/dashboard/api-keys). Export it as `INFERENCE_API_KEY` or pass it directly to `openai.OpenAI`.

## Model Initialization

To create a model instance, use the `from_openai` function. It takes 2 arguments:

- `client`: an `openai.OpenAI` instance configured with `base_url="https://api.inference.net/v1"`
- `model_name`: a model ID from `GET https://api.inference.net/v1/models` (for example `deepseek-v4.1-flash-1017`, `moonshotai/kimi-k3.1-pro`, or `inference-net/schematron-v2-turbo`)

For instance:

```python
import os
import openai
import outlines
from pydantic import BaseModel

# Create the client
client = openai.OpenAI(
    base_url="https://api.inference.net/v1",
    api_key=os.environ["INFERENCE_API_KEY"],
)

# Create the model
model = outlines.from_openai(
    client,
    "deepseek-v4.1-flash-1017",
)

# Generate structured output
class Release(BaseModel):
    name: str
    year: int

response = model("Return Python 3.12 release info as JSON.", Release)
```

The [Inference.net model catalog](https://inference.net/models) and `GET https://api.inference.net/v1/models` list available models and context windows. Keep in mind that some models do not support `json_schema` response formats and may return a 400 error code as a result.

## Related Documentation

For specific implementations that use OpenAI-compatible APIs:

- [OpenAI](./openai.md): The original OpenAI API implementation
- [OpenAI compatible API](./openai_compatible.md): Details on how to use OpenAI-compatible APIs
