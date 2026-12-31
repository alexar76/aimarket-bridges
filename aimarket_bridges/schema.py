"""JSON Schema → pydantic model, for frameworks that will not take a schema as data.

The three target frameworks disagree about how a tool declares its arguments, and the
disagreement is the whole reason this module exists (verified against installed versions on
2026-07-29, not from memory — all three had moved past what documentation suggested):

    langchain-core 1.5.2   `args_schema` accepts a raw JSON Schema **dict**. Nothing to do.
    crewai 1.15.8          `args_schema` accepts a dict and converts it ITSELF — but its
                           converter cannot, so a model must be supplied. See below.
    autogen-core 0.7.5     `FunctionTool` derives the schema from a function's type
                           ANNOTATIONS; `BaseTool` takes an explicit `args_type` model.

An earlier version of this note claimed crewai raises ``AttributeError: 'dict' object has no
attribute 'model_fields'`` on a dict. That was wrong, and worth correcting rather than
quietly deleting: the conclusion happened to be right for a reason nobody had measured. What
1.15.8 actually does is feed the dict to its own ``create_model_from_schema``, which refuses
UNION TYPES — ``Unsupported JSON schema type: ['string', 'integer']``. Ten of the 47 live
capabilities die there (percola, fermat, ablation, landauer and fourier, each producer and
its verifier), and this module builds all ten. Even on the 37 that survive, crewai's
converter knows nothing of the alias inversion below, so the rewritten name would go out on
the wire. So: hand crewai a model, and not because a dict cannot be passed.

So a capability whose interface arrives as JSON — which is what a federated hub can serve,
since the capability lives on someone else's machine — needs a model built at runtime for
two of the three.

Scope is deliberately the schemas that actually exist rather than the specification. All 47
capabilities in the live catalogue were surveyed first: primitives, union types like
``["string", "integer"]``, arrays including arrays-of-arrays, nested objects, ``enum``,
``default``, ``minimum``/``maximum``, ``required`` — and ``oneOf``, which a first pass over
the catalogue missed because it only looked at top-level property keys. `unsupported_keywords`
walks into ``items`` too and found four capabilities using it: a fermat edge is either
``[from, to, cost]`` or an object, and a kantor point is either an array of numbers or a
single number. Both are genuine polymorphism, so ``oneOf``/``anyOf`` map to a Union.

That is exactly why the reporter exists: silently dropping a constraint lets a tool
advertise an interface it does not honour, and the failure then surfaces far away, as the
capability refusing input the model was told was valid. There is still no ``allOf`` or
``$ref``, so reference resolution is not implemented — and would be reported if it appeared.

The reporter itself was wrong in both directions until 0.2.3, and a reader met it on the first
call of the README's example (2026-12-30: 28 warning lines before the result, over a catalogue
that had grown to 354 capabilities from other sellers too):

* It reported keywords that restrict nothing. ``example``, ``examples`` and ``format`` are
  annotations: a schema accepts the same values with or without them. They are now carried
  into the schema the model is shown and never reported; ``x-`` extensions are ignored.
* It did NOT report what it silently dropped. ``minimum``, ``maximum``, ``minLength``,
  ``pattern``, ``minItems`` and their siblings were listed as understood and then never
  reached the model: the field was a bare ``int`` or ``str``. They are now pydantic
  constraints, so the tool advertises them and refuses a bad value before the call is billed.
* ``const``, ``uniqueItems``, an ``enum`` too long to show, and "one of these groups of
  properties must be present" (an object's ``anyOf``/``oneOf`` whose branches are bare
  ``required`` lists, how sixteen live capabilities say "coordinates or a city or a device")
  were reported and are now modelled.

What is still reported is what is still lost: ``allOf``, ``$ref``, ``not``, ``if``/``then``,
``patternProperties``, an ``anyOf`` of another shape on an object, and an input that is not an
object at all (one live capability takes a binary string; a tool can only send an object).

The same trap applies to NAMES, which is why sanitised fields carry an ``alias``. Three live
properties are not legal Python identifiers — ``fourier.verify@v1``'s ``lambda`` (a keyword,
and REQUIRED) and the ``from`` key inside a ``fermat.route@v1`` / ``fermat.verify@v1`` edge
object. Renaming them to ``lambda_`` / ``from_`` and stopping there produces a tool that
advertises an argument no capability accepts and sends one no capability reads: a refusal on
a call that was already billed. The alias makes the rewrite round-trip, because pydantic
emits it in both ``model_json_schema()`` and ``model_dump(by_alias=True)``.
"""

from __future__ import annotations

import json
import keyword
import re
from typing import Annotated, Any, Literal, Union

from pydantic import AfterValidator, ConfigDict, Field, create_model, model_validator

__all__ = ["model_from_schema", "python_type_for", "unsupported_keywords", "SchemaError"]


class SchemaError(ValueError):
    """The schema cannot be represented as a pydantic model."""


# Keywords that restrict nothing: a schema accepts exactly the same values with or without them,
# so leaving one out of a model cannot make a tool's interface looser. Never reported.
_ANNOTATIONS = frozenset(
    {"title", "description", "default", "example", "examples", "format", "$schema", "$id",
     "$comment", "deprecated", "readOnly", "writeOnly", "contentMediaType", "contentEncoding"}
)
# Of those, the ones a calling model can use, carried into the schema it is shown next to the
# argument (``example`` is OpenAPI's spelling and what eleven live capabilities use).
_SHOWN = ("format", "examples", "example", "deprecated", "readOnly", "writeOnly",
          "contentMediaType", "contentEncoding")

# Keywords this module understands. Anything else in a schema is reported rather than
# quietly ignored — see unsupported_keywords().
_KNOWN_ROOT = frozenset({"type", "properties", "required", "additionalProperties"}) | _ANNOTATIONS
_KNOWN_PROP = frozenset(
    {"type", "enum", "const", "items", "properties", "required",
     "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
     "minItems", "maxItems", "uniqueItems", "minLength", "maxLength", "pattern",
     "minProperties", "maxProperties", "additionalProperties", "oneOf", "anyOf"}
) | _ANNOTATIONS
_UNMODELLED = frozenset({"allOf", "not", "$ref", "$defs", "definitions",
                         "if", "then", "else", "patternProperties", "propertyNames"})

_PRIMITIVES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "null": type(None),
}

#: Largest ``enum`` rendered as a Literal, that is, shown to the model value by value. A longer one
#: (the live ``esim.quote@v1`` lists 205 countries) is checked before the call and not shown.
MAX_ENUM_MEMBERS = 64

_IDENT = re.compile(r"[^0-9a-zA-Z_]")


def _safe_name(raw: str) -> str:
    """A usable Python identifier for a model name, never a keyword."""
    name = _IDENT.sub("_", raw).strip("_") or "Args"
    if name[0].isdigit():
        name = f"C{name}"
    if keyword.iskeyword(name):
        name = f"{name}_"
    return name


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_object(node: dict[str, Any]) -> bool:
    return node.get("type") == "object" or isinstance(node.get("properties"), dict)


def _required_groups(node: dict[str, Any], key: str) -> list[tuple[str, ...]] | None:
    """The property groups of an object's ``anyOf``/``oneOf`` whose every branch is a bare ``required`` list.

    That shape says "at least one (anyOf) or exactly one (oneOf) of these sets must be present":
    ``gaia.weather.read@v1`` takes ``latitude`` and ``longitude``, or ``city``, or ``device_id``.
    ``[]`` when the keyword is absent; ``None`` when a branch says anything else, which this
    module does not model and `unsupported_keywords` reports.
    """
    branches = node.get(key)
    if branches is None:
        return []
    if not isinstance(branches, list) or not branches:
        return None
    groups: list[tuple[str, ...]] = []
    for branch in branches:
        if not isinstance(branch, dict):
            return None
        names = branch.get("required")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            return None
        if any(k != "required" and k not in _ANNOTATIONS and not k.startswith("x-") for k in branch):
            return None
        groups.append(tuple(names))
    return groups


def _reachable_groups(node: dict[str, Any], key: str) -> list[tuple[str, ...]]:
    """`_required_groups` without the groups that name a property the object does not declare.

    ``gaia.weather.read@v1`` also takes ``lat`` with ``lon`` and three more spellings it never
    lists under ``properties``. A typed model has a field per declared property and sends nothing
    else, so those groups cannot be met through it: they are neither shown nor checked.
    """
    declared = node.get("properties")
    declared = declared if isinstance(declared, dict) else {}
    return [g for g in (_required_groups(node, key) or []) if all(name in declared for name in g)]


def _says_groups(node: dict[str, Any]) -> bool:
    """Whether an object's ``anyOf``/``oneOf`` are all of the required-groups shape (and one is present)."""
    found = [_required_groups(node, key) for key in ("anyOf", "oneOf") if key in node]
    return bool(found) and all(found)


def _long_enum_base(enum: list[Any]) -> type | None:
    """The one primitive type every member of a long enum has, or None: only then can it be checked unseen."""
    base = type(enum[0]) if enum else None
    return base if base in (str, int, float, bool) and all(type(v) is base for v in enum) else None


def _one_of(allowed: frozenset[Any], total: int) -> Any:
    def check(value: Any) -> Any:
        if value not in allowed:
            raise ValueError(f"{value!r} is not one of the {total} values this argument accepts")
        return value
    return check


def _unique(items: list[Any]) -> list[Any]:
    seen: set[str] = set()
    for item in items:
        mark = json.dumps(item, sort_keys=True, default=str)
        if mark in seen:
            raise ValueError(f"items must be unique; {item!r} is given twice")
        seen.add(mark)
    return items


def python_type_for(spec: Any, *, path: str = "") -> Any:
    """Python type annotation for one JSON Schema node: its type, with the constraints on its value.

    ``Any`` for an untyped or unrecognised property: a tool that accepts a value it cannot
    describe is still usable, whereas refusing to build the whole model over one loose field
    would drop a working capability from the catalogue entirely.

    The constraints travel WITH the type (``Annotated[int, Field(ge=1)]``), so they hold wherever
    the node sits: a property, the items of an array, the values of a map, one branch of a
    union. Five live capabilities bound the items of an array and nine type the values of a map;
    both were a bare ``list[str]`` and ``dict[str, Any]`` until 0.2.3.
    """
    if not isinstance(spec, dict):
        return Any
    bare = _bare_type(spec, path)
    enforced, _ = _constraints(spec)
    return Annotated[bare, Field(**enforced)] if enforced and bare is not Any else bare


def _bare_type(spec: dict[str, Any], path: str) -> Any:
    """The type alone; `python_type_for` adds the constraints."""

    # An enum pins the value set more tightly than its type does, and every framework here
    # forwards Literal into the JSON Schema it shows the model.
    enum = spec.get("enum")
    if isinstance(enum, list) and enum and all(
        isinstance(v, (str, int, float, bool)) for v in enum
    ):
        if len(enum) > MAX_ENUM_MEMBERS:
            # Every member is rendered into the JSON Schema the model is shown, so a
            # peer-authored 100k-member enum is a token bomb in the tool definition — paid for
            # on every single request, whether the tool is called or not. The model is shown
            # the member type and told the list is closed (_field_for); the value is still
            # checked against the whole list before the call, so a wrong one is refused here
            # and not by the capability, on a call already billed.
            base = _long_enum_base(enum)
            if base is None:
                return Any  # members of several types: neither shown nor checked, and reported
            return Annotated[base, AfterValidator(_one_of(frozenset(enum), len(enum)))]
        return Literal[tuple(enum)]  # type: ignore[return-value]

    # const: the one value the capability takes (a contract name, a version).
    if "const" in spec and isinstance(spec["const"], (str, int, float, bool)):
        return Literal[spec["const"]]  # type: ignore[return-value]

    # An object that says which GROUPS of its properties must be present is still one object:
    # model_from_schema checks the groups. Without this the branches below read each bare
    # ``required`` list as an untyped alternative and the whole object became ``Any``.
    if _is_object(spec) and _says_groups(spec):
        nested = spec.get("properties")
        if isinstance(nested, dict) and nested:
            return model_from_schema(spec, name=_safe_name(path or "Nested"))
        return dict[str, Any]

    # oneOf / anyOf: genuinely different accepted shapes. Treated identically here — the
    # distinction is that oneOf demands exactly one branch match and anyOf at least one,
    # which is a validation nuance no framework's tool-schema layer enforces anyway.
    branches = spec.get("oneOf") or spec.get("anyOf")
    if isinstance(branches, list) and branches:
        members = []
        for i, branch in enumerate(branches):
            member = python_type_for(branch, path=f"{path}_alt{i}")
            if member is Any:
                # One unrepresentable branch makes the whole union meaningless: Any already
                # admits everything the other branches would.
                return Any
            if member not in members:
                members.append(member)
        if not members:
            return Any
        if len(members) == 1:
            return members[0]
        return Union[tuple(members)]  # type: ignore[return-value]

    declared = spec.get("type")

    # Union types, e.g. {"type": ["string", "integer"]} — 8 of these in the live catalogue.
    if isinstance(declared, list):
        members = [_PRIMITIVES[t] for t in declared if t in _PRIMITIVES]
        # A union that names a container is not expressible as a simple Union of primitives.
        if any(t in ("array", "object") for t in declared):
            return Any
        if not members:
            return Any
        if len(members) == 1:
            return members[0]
        return Union[tuple(members)]  # type: ignore[return-value]

    if declared in _PRIMITIVES:
        return _PRIMITIVES[declared]

    if declared == "array":
        items = spec.get("items")
        if isinstance(items, list):
            # Tuple-style `items` (positional). Not in the live catalogue; a plain list
            # keeps the tool callable instead of failing to build.
            return list[Any]
        listed = list[python_type_for(items, path=f"{path}[]")] if items else list[Any]
        if spec.get("uniqueItems") is True:
            return Annotated[listed, AfterValidator(_unique)]
        return listed

    if declared == "object":
        nested = spec.get("properties")
        if isinstance(nested, dict) and nested:
            return model_from_schema(spec, name=_safe_name(path or "Nested"))
        # A map: keys are the caller's own (node labels, step ids) and every value has one schema.
        values = spec.get("additionalProperties")
        return dict[str, python_type_for(values, path=f"{path}_value") if isinstance(values, dict) else Any]

    return Any


def _unique_field_name(prop: str, taken: set[str]) -> str:
    """A field name for ``prop`` that no earlier property in this model already claimed.

    ``_safe_name`` is not injective: ``a-b`` and ``a_b`` both become ``a_b``, as do ``x.y``
    and ``x_y``, and ``from`` collides with a literal ``from_``. Building the field dict
    without checking meant the second property simply overwrote the first, and the damage was
    not one lost optional argument:

        properties: {"a-b": required string, "a_b": optional integer}
        -> model fields:  ['a_b']
        -> schema shown to the model:  properties ['a_b'], required None

    The requirement vanished entirely, so the model never sends ``a-b``, the capability
    refuses the call, and the call was already billed. The surviving field's alias also
    carried the WRONG property name onto the wire.

    Suffixing is deterministic — the same schema must produce the same model on every run, or
    a saved agent graph stops matching the tools it was built against — and the alias keeps
    each field pointing at the property it actually came from, so both go out correctly.
    """
    base = _safe_name(prop)
    if base not in taken:
        taken.add(base)
        return base
    for i in range(2, 1000):
        candidate = f"{base}_{i}"
        if candidate not in taken:
            taken.add(candidate)
            return candidate
    raise SchemaError(f"cannot find a free field name for property {prop!r}")


def _constraints(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(enforced, shown)``: the schema's value constraints as pydantic Field arguments, and those
    pydantic cannot apply to this property's type, which are still shown to the model.

    Until 0.2.3 none of these reached the model: ``minimum``, ``pattern`` and the rest were in
    the list of understood keywords and the field was a bare ``int`` or ``str``. A constraint is
    enforced only where the property is one plain type; on a union, an enum or a nested object
    pydantic would refuse to build the model at all, and one capability's odd schema must not
    take the tool away, so there the keyword is carried into the shown schema as it is.
    """
    declared = spec.get("type")
    plain = isinstance(declared, str) and not any(k in spec for k in ("enum", "const", "oneOf", "anyOf"))
    enforced: dict[str, Any] = {}
    shown: dict[str, Any] = {}

    def put(keyword_: str, argument: str, value: Any, applies: bool) -> None:
        if applies:
            enforced[argument] = value
        else:
            shown[keyword_] = value

    numeric = plain and declared in ("integer", "number")
    low, high = spec.get("minimum"), spec.get("maximum")
    exclusive_low, exclusive_high = spec.get("exclusiveMinimum"), spec.get("exclusiveMaximum")
    if _number(low):
        # Draft 4 wrote the exclusive bound as a boolean beside ``minimum``; later drafts as a number.
        put("minimum", "gt" if exclusive_low is True else "ge", low, numeric)
    if _number(high):
        put("maximum", "lt" if exclusive_high is True else "le", high, numeric)
    if _number(exclusive_low):
        put("exclusiveMinimum", "gt", exclusive_low, numeric)
    if _number(exclusive_high):
        put("exclusiveMaximum", "lt", exclusive_high, numeric)
    step = spec.get("multipleOf")
    if _number(step) and step > 0:
        # Enforced for whole numbers only. A fractional step is a floating-point remainder, and
        # refusing 0.3 for not being a multiple of 0.1 would stop a call the capability takes.
        put("multipleOf", "multiple_of", step, plain and declared == "integer" and isinstance(step, int))

    def length(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    text = plain and declared == "string"
    if length(spec.get("minLength")):
        put("minLength", "min_length", spec["minLength"], text)
    if length(spec.get("maxLength")):
        put("maxLength", "max_length", spec["maxLength"], text)
    pattern = spec.get("pattern")
    if isinstance(pattern, str) and pattern:
        try:
            re.compile(pattern)
            usable = True
        except re.error:
            usable = False  # an ECMA-262 form Python's `re` lacks: shown, not enforced
        put("pattern", "pattern", pattern, text and usable)

    array = plain and declared == "array"
    if length(spec.get("minItems")):
        put("minItems", "min_length", spec["minItems"], array)
    if length(spec.get("maxItems")):
        put("maxItems", "max_length", spec["maxItems"], array)

    # A map (an object without its own properties) can bound how many keys it takes.
    a_map = plain and declared == "object" and not spec.get("properties")
    if length(spec.get("minProperties")):
        put("minProperties", "min_length", spec["minProperties"], a_map)
    if length(spec.get("maxProperties")):
        put("maxProperties", "max_length", spec["maxProperties"], a_map)
    return enforced, shown


def _field_for(spec: Any, *, required: bool, alias: str | None = None) -> Any:
    """A pydantic FieldInfo carrying what the schema declares about one property: its description
    and default, the constraints on its value, and the annotations a calling model can use."""
    description = spec.get("description") if isinstance(spec, dict) else None
    kwargs: dict[str, Any] = {}
    if isinstance(spec, dict):
        # The enforced constraints are in the type already (python_type_for); here go the ones
        # pydantic could not apply to this type, and the annotations, both for the model to read.
        _, shown = _constraints(spec)
        shown.update({key: spec[key] for key in _SHOWN if key in spec})
        if spec.get("uniqueItems") is True:
            shown["uniqueItems"] = True  # checked by python_type_for's validator; shown here
        enum = spec.get("enum")
        if isinstance(enum, list) and len(enum) > MAX_ENUM_MEMBERS and _long_enum_base(enum):
            note = f"One of {len(enum)} allowed values; the list is too long to show here."
            description = f"{description} {note}" if description else note
        if shown:
            kwargs["json_schema_extra"] = shown
    if description:
        # The one piece of metadata that matters most: it is what the calling model reads to
        # decide whether this tool is the right one and what to pass it.
        kwargs["description"] = str(description)
    if alias:
        # Only set when _safe_name had to rewrite the property name. The alias is the name the
        # CAPABILITY uses, and it is what pydantic then emits in `model_json_schema()`
        # (by_alias=True is its default) and in `model_dump(by_alias=True)` — so the model is
        # shown the real argument name and the invoke body carries it back. Without this the
        # rewrite is one-way: `lambda` is advertised and sent as `lambda_`, which is a
        # guaranteed refusal on a call the operator has already paid for.
        kwargs["alias"] = alias

    if required:
        return Field(..., **kwargs)
    if isinstance(spec, dict) and "default" in spec:
        return Field(spec["default"], **kwargs)
    return Field(None, **kwargs)


def model_from_schema(schema: dict[str, Any], *, name: str = "Args") -> type:
    """Build a pydantic model from a JSON Schema object.

    An optional field becomes ``T | None`` with a default rather than staying required:
    pydantic would otherwise demand every property, and a model asked to fill in arguments
    it was told are optional invents values for them.
    """
    if not isinstance(schema, dict):
        raise SchemaError(f"schema must be an object, got {type(schema).__name__}")

    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        # A capability taking no arguments is legitimate (a beacon, a status read). An empty
        # model is the honest representation, not an error.
        return create_model(_safe_name(name))

    required = schema.get("required")
    required_names = set(required) if isinstance(required, list) else set()

    fields: dict[str, Any] = {}
    taken: set[str] = set()
    for prop, spec in properties.items():
        field_name = _unique_field_name(prop, taken)
        is_required = prop in required_names
        annotation = python_type_for(spec, path=f"{name}_{field_name}")
        if not is_required:
            annotation = annotation | None if annotation is not Any else Any
        # `alias` whenever the field name differs from the property the capability expects —
        # three live properties need it, and one of them (fourier.verify@v1's `lambda`) is
        # REQUIRED, so without the alias that capability cannot be called at all. `from` in a
        # fermat edge is the nested case. A de-collided name (see _unique_field_name) needs it
        # for the same reason.
        alias = prop if field_name != prop else None
        fields[field_name] = (annotation, _field_for(spec, required=is_required, alias=alias))

    # "One of these groups of properties must be present" (_required_groups): shown to the model
    # as the same anyOf/oneOf the capability declares, and checked before the call. A group names
    # the capability's property; the model's field can be spelled otherwise (see alias above).
    field_of = dict(zip(properties, fields, strict=True))
    shown: dict[str, Any] = {}
    validators: dict[str, Any] = {}
    for key in ("anyOf", "oneOf"):
        groups = _reachable_groups(schema, key)
        if groups:
            shown[key] = [{"required": list(group)} for group in groups]
            validators[f"require_{key}"] = model_validator(mode="after")(_group_check(key, groups, field_of))

    # populate_by_name so BOTH spellings validate. Callers that were written against the
    # pydantic field name (crewai's bridge passes `lambda_=...`) keep working, while a model
    # reading the aliased JSON Schema can send the capability's own `lambda`.
    # regex_engine: a schema's `pattern` is ECMA-262, which Python's `re` follows far more closely
    # than the default Rust engine does (look-arounds and back-references are common in the wild).
    config = ConfigDict(populate_by_name=True, regex_engine="python-re")
    if shown:
        config["json_schema_extra"] = shown
    return create_model(_safe_name(name), __config__=config, __validators__=validators or None, **fields)


def _group_check(key: str, groups: list[tuple[str, ...]], field_of: dict[str, str]) -> Any:
    """A model validator for an object's ``anyOf`` (at least one) or ``oneOf`` (exactly one) of
    required-property groups.

    A property counts as given when its value is not None, a default included: that is what
    the model-building adapters put in the request (they send the model's values without the
    nulls), so the check agrees with what the capability then receives."""
    def given(model: Any, group: tuple[str, ...]) -> bool:
        return all(name in field_of and getattr(model, field_of[name], None) is not None for name in group)

    def check(model: Any) -> Any:
        met = [group for group in groups if given(model, group)]
        listed = "; or ".join(" and ".join(group) for group in groups)
        if not met:
            raise ValueError(f"give one of these sets of arguments: {listed}")
        if key == "oneOf" and len(met) > 1:
            raise ValueError(f"give exactly one of these sets of arguments, not several: {listed}")
        return model
    return check


def unsupported_keywords(schema: dict[str, Any]) -> list[str]:
    """What a schema says that a model built here does NOT carry, as ``path:keyword`` strings.

    Exists so a bridge can WARN instead of pretending. A dropped ``allOf`` or ``$ref`` means
    the tool advertises an interface it does not actually honour, and the failure surfaces
    much later as the capability refusing input the model was told was valid.

    Only real losses are listed. Annotations (``example``, ``format``, ``title`` and the
    like) restrict nothing and ``x-`` keys are an extension's own business; constraints,
    ``const``, long enums, unique items and required-property groups are modelled. A root
    that is not an object is listed as ``.:type=<type>``: a tool can only send an object.
    """
    found: list[str] = []

    def walk(node: Any, path: str, *, root: bool = False) -> None:
        if not isinstance(node, dict):
            return
        where = path or "."
        known = _KNOWN_ROOT if root else _KNOWN_PROP
        declared = node.get("type")
        if root and declared not in (None, "object") and not (isinstance(declared, list) and "object" in declared):
            found.append(f".:type={declared if isinstance(declared, str) else '|'.join(map(str, declared)) if isinstance(declared, list) else declared}")
        enum = node.get("enum")
        if isinstance(enum, list) and len(enum) > MAX_ENUM_MEMBERS and _long_enum_base(enum) is None:
            found.append(f"{where}:enum[{len(enum)}>{MAX_ENUM_MEMBERS}]")
        for key in node:
            if key in _ANNOTATIONS or key.startswith("x-"):
                continue
            if key in ("anyOf", "oneOf"):
                branches = node[key]
                if _is_object(node) or root:
                    # On an object the keyword must be the required-groups shape to be modelled,
                    # and at least one group must be made of properties the object declares.
                    if _required_groups(node, key) is None or not _reachable_groups(node, key):
                        found.append(f"{where}:{key}")
                elif isinstance(branches, list):
                    for n, branch in enumerate(branches):  # a union of shapes: look inside each
                        walk(branch, f"{path}|{n}")
                continue
            if key in _UNMODELLED or key not in known:
                found.append(f"{where}:{key}")
        properties = node.get("properties")
        for prop, spec in (properties.items() if isinstance(properties, dict) else ()):
            walk(spec, f"{path}.{prop}" if path else prop)
        items = node.get("items")
        if isinstance(items, dict):
            walk(items, f"{path}[]")
        values = node.get("additionalProperties")
        if isinstance(values, dict):
            if isinstance(properties, dict) and properties:
                # Named properties AND typed extra keys: the model sends its named fields only.
                found.append(f"{where}:additionalProperties")
            else:
                walk(values, f"{path}{{}}")  # a map: its values are modelled, look inside them

    walk(schema, "", root=True)
    return sorted(set(found))
