"""Public v1 schema contracts for lenient deserialization."""

import pytest
from pydantic import TypeAdapter, ValidationError

from acp.schema import (
    CumulativeUsage,
    HttpHeader,
    HttpMcpServer,
    McpServerHttp,
    NewSessionRequest,
    QuotaMeter,
    QuotaPool,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallUpdate,
    Usage,
    UsageUpdate,
    WriteTextFileRequest,
)


def test_meta_is_salvaged_to_none() -> None:
    request = WriteTextFileRequest.model_validate({
        "sessionId": "s",
        "path": "/p",
        "content": "x",
        "_meta": "not-a-dict",
    })
    assert request.field_meta is None


def test_default_on_error_field_is_salvaged() -> None:
    # Schema 1.33 dropped x-deserialize-default-on-error from ReadTextFileRequest.line; ToolCallLocation.line keeps it.
    salvaged = ToolCallLocation.model_validate({"path": "/p", "line": "nan"})
    assert salvaged.line is None
    kept = ToolCallLocation.model_validate({"path": "/p", "line": 5})
    assert kept.line == 5


def test_skip_invalid_items_on_generated_model() -> None:
    good = {"type": "content", "content": {"type": "text", "text": "ok"}}
    update = ToolCallUpdate.model_validate({"toolCallId": "t", "content": [good, {"bogus": 1}]})
    assert len(update.content or []) == 1


def test_dual_annotated_optional_list_salvages_a_malformed_container() -> None:
    update = ToolCallUpdate.model_validate({"toolCallId": "t", "locations": {"path": "/p"}})
    assert update.locations is None


def test_tool_call_update_rejects_incompatible_local_location_model() -> None:
    with pytest.raises(ValidationError):
        ToolCallUpdate(
            tool_call_id="t",
            locations=[ToolCallLocation(path="/p"), TextContentBlock(text="x")],  # type: ignore[list-item]
        )


def test_new_session_request_rejects_untagged_mcp_server_instance() -> None:
    headers = [HttpHeader(name="Authorization", value="Bearer x")]
    untagged = McpServerHttp(name="m", url="http://127.0.0.1:1/mcp", headers=headers)
    with pytest.raises(ValidationError):
        NewSessionRequest(cwd="/w", mcp_servers=[untagged])  # type: ignore[list-item]
    ok = NewSessionRequest(
        cwd="/w", mcp_servers=[HttpMcpServer(name="m", url="http://127.0.0.1:1/mcp", headers=headers)]
    )
    assert [s.name for s in ok.mcp_servers] == ["m"]
    # Incoming JSON is unchanged: the same fields as a dict parse (type defaults to "http"),
    # and since schema 1.33 (`mcpServers` is no longer `x-deserialize-skip-invalid-items`) a
    # malformed server is an error, not skipped.
    wire = NewSessionRequest.model_validate({"cwd": "/w", "mcpServers": [{"name": "m", "url": "u", "headers": []}]})
    assert [s.name for s in wire.mcp_servers] == ["m"]
    with pytest.raises(ValidationError):
        NewSessionRequest.model_validate({
            "cwd": "/w",
            "mcpServers": [{"name": "m", "url": "u", "headers": []}, {"bogus": 1}],
        })


def test_constructor_rejects_invalid_default_on_error_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCallProgress(tool_call_id="t", status="running")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", kind="bogus")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallLocation(path="/p", line="nan")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        WriteTextFileRequest(session_id="s", path="/p", content="x", field_meta="not-a-dict")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", locations=[{"path": "/p", "line": "nan"}])  # type: ignore[list-item]


def test_constructor_rejects_invalid_list_items() -> None:
    with pytest.raises(ValidationError):
        ToolCallUpdate(tool_call_id="t", content=[{"bogus": 1}])  # type: ignore[list-item]


def test_deserialization_entry_points_stay_lenient() -> None:
    from_dict = ToolCallUpdate.model_validate({"toolCallId": "t", "status": "running", "kind": "bogus"})
    assert from_dict.status is None
    assert from_dict.kind is None

    from_json = ToolCallUpdate.model_validate_json('{"toolCallId":"t","status":"running","kind":"bogus"}')
    assert from_json.status is None
    assert from_json.kind is None

    from_adapter = TypeAdapter(ToolCallUpdate).validate_python({"toolCallId": "t", "status": "running"})
    assert from_adapter.status is None


def test_quota_and_usage_lenient_wire_vs_strict_constructor() -> None:
    # Wire deserialization skips invalid pools/meters and salvages bad optional fields.
    response = QuotaStatusResponse.model_validate({
        "pools": [
            {"bogus": True},
            {
                "poolId": "plan",
                "url": "not-a-uri",
                "meters": [
                    {"bogus": True},
                    {"meterId": "5h", "resetsAt": "not-a-date", "usedPercent": "bad"},
                ],
            },
        ]
    })
    assert len(response.pools) == 1
    assert response.pools[0].url is None
    assert len(response.pools[0].meters) == 1
    assert response.pools[0].meters[0].resets_at is None
    assert response.pools[0].meters[0].used_percent is None

    notification = QuotaStatusUpdateNotification.model_validate({
        "pools": [{"bogus": True}, {"poolId": "p", "meters": []}]
    })
    assert [p.pool_id for p in notification.pools] == ["p"]

    # Direct construction rejects invalid fields and invalid list items.
    with pytest.raises(ValidationError):
        QuotaPool(pool_id="plan", url="not-a-uri", meters=[])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuotaMeter(meter_id="5h", resets_at="not-a-date")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuotaStatusResponse(pools=[{"bogus": True}])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        Usage(total_tokens=10, input_tokens=-1)
    with pytest.raises(ValidationError):
        CumulativeUsage(total_tokens=10, models=[{"bogus": True}])  # type: ignore[list-item]

    # Malformed cumulativeUsage on the wire is salvaged AND removed from model_fields_set,
    # while explicit null remains in model_fields_set and serializes as null.
    salvaged_usage = Usage.model_validate({"totalTokens": 10, "inputTokens": -1, "outputTokens": "bad"})
    assert salvaged_usage.total_tokens == 10
    assert salvaged_usage.input_tokens is None
    assert salvaged_usage.output_tokens is None
    assert "input_tokens" not in salvaged_usage.model_fields_set

    salvaged_update = UsageUpdate.model_validate({
        "sessionUpdate": "usage_update",
        "used": 10,
        "size": 100,
        "cumulativeUsage": {"bad": 1},
    })
    assert salvaged_update.cumulative_usage is None
    assert "cumulative_usage" not in salvaged_update.model_fields_set
    assert "cumulativeUsage" not in salvaged_update.model_dump(mode="json", by_alias=True, exclude_none=True)

    cleared_update = UsageUpdate.model_validate({
        "sessionUpdate": "usage_update",
        "used": 10,
        "size": 100,
        "cumulativeUsage": None,
    })
    assert cleared_update.cumulative_usage is None
    assert "cumulative_usage" in cleared_update.model_fields_set
    assert cleared_update.model_dump(mode="json", by_alias=True, exclude_none=True)["cumulativeUsage"] is None
