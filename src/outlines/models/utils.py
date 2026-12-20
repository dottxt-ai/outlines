_SUBSCHEMA_MAP_KEYS = (
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
)

_SUBSCHEMA_LIST_KEYS = (
    "anyOf",
    "oneOf",
    "allOf",
    "prefixItems",
)

_SUBSCHEMA_KEYS = (
    "additionalProperties",
    "items",
    "additionalItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
)


def set_additional_properties_false_json_schema(schema: dict) -> dict:
    """Set additionalProperties to False on all object schemas.

    Recursively walks the JSON schema and, for every object schema, sets
    ``additionalProperties`` to False unless it is already present. An object
    schema is one whose ``type`` is ``"object"`` or, for a nullable object, a
    list containing ``"object"`` (e.g. ``["object", "null"]``).

    Only JSON Schema subschema positions are traversed so literal values inside
    data keywords such as ``default``, ``const``, ``enum``, and ``examples``
    are left untouched.

    Parameters
    ----------
    schema
        The JSON schema to modify

    Returns
    -------
    dict
        The modified schema with additionalProperties set to False
    """

    def _walk(node):
        if not isinstance(node, dict):
            return
        # Only an object *schema* should get ``additionalProperties``. Keying
        # off the string ``"object"`` appearing anywhere would wrongly add the
        # keyword to non-object schemas, e.g. a string field with
        # ``const``/``default``/``title`` equal to ``"object"``, which the
        # OpenAI API then rejects. ``type`` may be the bare string or a list
        # such as ``["object", "null"]`` for a nullable object.
        node_type = node.get("type")
        is_object = node_type == "object" or (
            isinstance(node_type, list) and "object" in node_type
        )
        if is_object and "additionalProperties" not in node:
            node["additionalProperties"] = False

        for key in _SUBSCHEMA_MAP_KEYS:
            submap = node.get(key)
            if isinstance(submap, dict):
                for subschema in submap.values():
                    _walk(subschema)

        for key in _SUBSCHEMA_LIST_KEYS:
            sublist = node.get(key)
            if isinstance(sublist, list):
                for subschema in sublist:
                    _walk(subschema)

        for key in _SUBSCHEMA_KEYS:
            sub = node.get(key)
            if isinstance(sub, dict):
                _walk(sub)
            elif isinstance(sub, list):
                for item in sub:
                    _walk(item)

    _walk(schema)
    return schema
