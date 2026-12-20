from outlines.models.utils import set_additional_properties_false_json_schema


def test_set_additional_properties_false_json_schema():
    # additionalProperties is not set
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name"],
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    target_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name"],
        "additionalProperties": False,
    }
    assert modified_schema == target_schema

    # additionalProperties is set to False
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name"],
        "additionalProperties": False,
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    assert modified_schema == schema

    # additionalProperties is set to True
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name"],
        "additionalProperties": True,
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    assert modified_schema == schema


def test_set_additional_properties_false_json_schema_nested_object():
    # nested object schemas get additionalProperties too
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
        "required": ["name"],
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    assert modified_schema["additionalProperties"] is False
    assert modified_schema["properties"]["address"]["additionalProperties"] is False


def test_set_additional_properties_false_json_schema_nullable_type_array():
    """Regression test: "type" can be a list (e.g. ["object", "null"]) per the
    JSON Schema spec, used to express a nullable object. Previously only the
    bare string "object" was checked, so nested nullable objects silently
    never got additionalProperties set, which OpenAI/Mistral strict mode
    rejects."""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": ["object", "null"],
                "properties": {"city": {"type": "string"}},
            },
        },
        "required": ["name"],
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    assert modified_schema["additionalProperties"] is False
    assert modified_schema["properties"]["address"]["additionalProperties"] is False


def test_set_additional_properties_false_json_schema_string_value_object():
    # A non-object schema whose value happens to equal the string "object"
    # (e.g. a Literal["object"] field emitted by pydantic as `const`) must NOT
    # get `additionalProperties`, which the OpenAI API rejects on non-objects.
    schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "const": "object", "title": "object"},
        },
        "required": ["kind"],
    }
    modified_schema = set_additional_properties_false_json_schema(schema)
    target_schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "const": "object", "title": "object"},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    assert modified_schema == target_schema
    assert "additionalProperties" not in modified_schema["properties"]["kind"]


def test_set_additional_properties_false_json_schema_preserves_data_keywords():
    # Literal JSON objects inside data keywords (`default`, `const`, `enum`,
    # `examples`) may happen to have `"type": "object"`, and must not be
    # mutated with `"additionalProperties": False`.
    schema = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "default": {"type": "object"},
                "examples": [{"type": "object", "nested": {"type": "object"}}],
            },
            "fixed": {"const": {"type": "object"}},
            "choices": {"enum": [{"type": "object"}, {"type": ["object", "null"]}]},
        },
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
            }
        },
        "anyOf": [
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"tag": {"type": "string"}},
                },
            }
        ],
    }

    modified_schema = set_additional_properties_false_json_schema(schema)

    assert modified_schema["additionalProperties"] is False
    assert modified_schema["properties"]["payload"]["additionalProperties"] is False
    assert modified_schema["$defs"]["Item"]["additionalProperties"] is False
    assert modified_schema["anyOf"][0]["items"]["additionalProperties"] is False
    assert modified_schema["properties"]["payload"]["default"] == {"type": "object"}
    assert modified_schema["properties"]["payload"]["examples"] == [
        {"type": "object", "nested": {"type": "object"}}
    ]
    assert modified_schema["properties"]["fixed"]["const"] == {"type": "object"}
    assert modified_schema["properties"]["choices"]["enum"] == [
        {"type": "object"},
        {"type": ["object", "null"]},
    ]
