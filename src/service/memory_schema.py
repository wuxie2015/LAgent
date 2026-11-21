"""Constrain generated memory records to the current response and source IDs."""


def _object(properties, required):
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def _references(refs, minimum=0):
    # No available evidence means that this array must remain empty.
    items = _object({"turn_id": {"type": "string"}, "message_id": {"type": "string"}},
                    ["turn_id", "message_id"])
    if refs:
        items["enum"] = refs
    return {"type": "array", "items": items, "minItems": minimum if refs else 0,
            "maxItems": 20 if refs else 0}


def memory_response_schema(contract, field, scope):
    text = {"type": "string", "minLength": 1, "maxLength": 1500}
    if field == "facts":
        properties = {name: text for name in ("subject", "predicate", "value")}
        properties.update({
            "kind": {"enum": ["user_fact", "user_preference", "project_fact", "environment_fact"]},
            "source_type": {"enum": ["user_asserted", "user_confirmed"] + (
                ["tool_observed"] if contract["source_type_allowed_evidence"]["tool_observed"] else [])},
            "scope_id": {"enum": list(dict.fromkeys([scope, "user"]))},
            "change_type": {"enum": ["assertion", "explicit_change", "explicit_correction", "conflict_candidate"]},
            "evidence": _references(contract["allowed_evidence"], 1),
        })
        item = _object(properties, list(properties))
        item["properties"]["valid_until"] = {"type": ["string", "null"]}
        maximum = 20 if contract["allowed_evidence"] else 0
    else:
        statuses = ["in_progress", "waiting_user", "blocked", "completed", "cancelled"]
        if contract["completed_requires_tool_evidence"] and not contract["successful_tool_evidence"]:
            statuses.remove("completed")
        properties = {
            "goal": {"type": "string", "minLength": 1, "maxLength": 1000},
            "status": {"enum": statuses},
            "evidence": _references(contract["required_user_evidence"], 1),
            "completion_evidence": _references(contract["allowed_completion_evidence"]),
            "acceptance_criteria": {"type": "array", "maxItems": 20,
                                    "items": {"type": "string", "maxLength": 1000}},
            "blockers": {"type": "array", "maxItems": 20,
                         "items": {"type": "string", "maxLength": 1000}},
            "next_step": {"type": ["string", "null"], "maxLength": 2000},
            "waiting_for": {"type": ["string", "null"], "maxLength": 2000},
            "steps": {"type": "array", "maxItems": 30, "items": _object({
                "description": {"type": "string"},
                "status": {"enum": ["pending", "in_progress", "completed", "failed"]},
                "evidence": _references(contract["allowed_completion_evidence"]),
            }, ["description", "status"])},
        }
        if contract["available_task_ids"]:
            properties["task_id"] = {"enum": contract["available_task_ids"]}
        ordinary = _object(dict(properties, status={"enum": [s for s in statuses if s != "completed"]}),
                           ["goal", "status", "evidence"])
        variants = [ordinary]
        if "completed" in statuses:
            refs = (contract["successful_tool_evidence"] if contract["completed_requires_tool_evidence"]
                    else contract["allowed_completion_evidence"])
            if refs:
                completed = _object(dict(properties, status={"enum": ["completed"]},
                                         completion_evidence=_references(refs, 1)),
                                    ["goal", "status", "evidence", "completion_evidence"])
                variants.append(completed)
        item = {"anyOf": variants}
        maximum = 10 if contract["required_user_evidence"] else 0
    return _object({
        "schema_version": {"type": "integer", "enum": [1]},
        "source_turn_ids": {"type": "array", "enum": [contract["source_turn_ids"]],
                            "items": {"type": "string"}},
        field: {"type": "array", "maxItems": maximum, "items": item},
    }, ["schema_version", "source_turn_ids", field])
