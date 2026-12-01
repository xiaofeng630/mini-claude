"""Shared memory contracts retained after retiring Legacy model extraction."""

import json
from copy import deepcopy
from dataclasses import asdict, replace, FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import litellm
import pytest
from jsonschema import Draft202012Validator

from repopilot.memory.extractor import (
    EXTRACTION_SCHEMA, CandidateRejection, ExtractionConfig, ExtractionError, ExtractionResult, MemoryCandidate,
    _contains_sensitive, _cost, _model_failure_details, _redact, _strict_json, _usage, _validate_evidence,
)
from repopilot.memory.rollout import RolloutEvent
from repopilot.model import LitellmModel, TokenUsage


def test_shared_raw_memory_schema_matches_original_contract():
    # Frozen pre-migration contract: changes to any field or bound must be explicit.
    original_schema = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "rollout_summary": {"type": "string", "minLength": 1, "maxLength": 8000},
            "candidates": {"type": "array", "maxItems": 32, "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "content": {"type": "string", "minLength": 1, "maxLength": 2000},
                    "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                                     "items": {"type": "string", "minLength": 1, "maxLength": 2048}},
                    "evidence_status": {"type": "string", "enum": ["user_stated", "verified", "inferred", "unverified"]},
                },
                "required": ["content", "evidence_ids", "evidence_status"],
            }},
        },
        "required": ["rollout_summary", "candidates"],
    }
    assert EXTRACTION_SCHEMA == original_schema
    Draft202012Validator.check_schema(EXTRACTION_SCHEMA)


def validate(evidence, item):
    _validate_evidence(item, {event.event_id: asdict(event) for event in evidence.events},
                       evidence.truncated_ids)
    return ExtractionResult('Shared evidence fixture', [MemoryCandidate(**item)])


@pytest.fixture
def evidence():
    def event(identifier, kind, role, content, **fields):
        return RolloutEvent(identifier, 1, 'source-' + identifier, '/message', kind, role, content, **fields)

    events = [
        event('user', 'message', 'user', 'Task: Prefer readable Python in this project; verify with pytest.'),
        event('call', 'tool_call', 'assistant', '{"command":"pytest -q"}',
              tool_name='bash', tool_call_id='command', step=1),
        event('result', 'tool_result', 'tool', '{"returncode":0,"output":"12 passed"}',
              tool_name='bash', tool_call_id='command', call_event_id='call', step=1),
        event('assistant', 'message', 'assistant', 'Perhaps a dependency cache caused the slowdown.'),
    ]
    return SimpleNamespace(events=events, truncated_ids=set())


def candidate(content='Readable Python is preferred for this project.', ids=None, status='user_stated'):
    return {'content': content, 'evidence_ids': ids if ids is not None else ['user'], 'evidence_status': status}


def response(*candidates, summary='Inspected the project and ran pytest; 12 tests passed.'):
    return json.dumps({'rollout_summary': summary, 'candidates': list(candidates)}, ensure_ascii=False)


@pytest.mark.parametrize('identifier', ['unknown', 'source-user', 'command', 'omitted-event'])
def test_only_retained_event_ids_are_accepted(evidence, identifier):
    with pytest.raises(ExtractionError) as caught:
        validate(evidence, candidate(ids=[identifier]))
    assert caught.value.code == 'unknown_evidence_id'


def test_context_metadata_is_not_factual_candidate_evidence(evidence):
    evidence.events.append(RolloutEvent('context', 5, 'ctx', '', 'context_update', 'metadata', ''))
    with pytest.raises(ExtractionError, match='non_evidence_event'):
        validate(evidence, candidate(ids=['context'], status='unverified'))


@pytest.mark.parametrize('ids,status,code', [(['assistant'], 'verified', 'verified_tool_evidence_required'), (['assistant', 'call', 'result'], 'verified', 'verified_tool_evidence_required'), (['user'], 'verified', 'verified_tool_evidence_required'), (['call'], 'verified', 'verified_tool_evidence_required'), (['result'], 'verified', 'unlinked_verified_tool_result'), (['assistant'], 'user_stated', 'user_evidence_required')])
def test_guesses_and_user_statements_cannot_be_promoted_to_verification(evidence, ids, status, code):
    with pytest.raises(ExtractionError, match=code):
        validate(evidence, candidate(ids=ids, status=status))


@pytest.mark.parametrize('text', ['Invalid response: retry', '[RepoPilot] task interrupted'])
def test_internal_user_role_notices_cannot_become_user_preferences(evidence, text):
    evidence.events[0].content = text
    with pytest.raises(ExtractionError, match='user_evidence_required'):
        validate(evidence, candidate())


@pytest.mark.parametrize('status', ['inferred', 'unverified'])
def test_explicitly_uncertain_candidates_can_cite_assistant_text(evidence, status):
    result = validate(evidence, candidate('A dependency cache might explain the slowdown.', ['assistant'], status))
    assert result.candidates[0].evidence_status == status


@pytest.mark.parametrize('payload', [{'returncode': 1, 'output': '12 failed'}, {'is_error': True, 'output': 'error'}])
def test_verified_failures_are_not_forced_to_success_only(evidence, payload):
    evidence.events[2].content = json.dumps(payload)
    result = validate(evidence, candidate('The test run reported a failure.', ['call', 'result'], 'verified'))
    assert result.candidates[0].evidence_status == 'verified'


@pytest.mark.parametrize('change', [{'call_event_id': None}, {'tool_call_id': 'different'}, {'tool_name': 'finish'}, {'content': '{"status":"finished"}'}, {'content': '{"returncode":true}'}, {'content': '{"returncode":0,"output_compacted":"micro"}'}, {'content': '{"returncode":0,"output_truncated":true}'}])
def test_unlinked_or_incomplete_tool_evidence_cannot_be_verified(evidence, change):
    evidence.events[2] = replace(evidence.events[2], **change)
    with pytest.raises(ExtractionError):
        validate(evidence, candidate(ids=['call', 'result'], status='verified'))


def test_finish_tool_does_not_independently_verify_assistant_claims(evidence):
    evidence.events[1].tool_name = evidence.events[2].tool_name = 'finish'
    with pytest.raises(ExtractionError, match='unlinked_verified_tool_result'):
        validate(evidence, candidate(ids=['call', 'result'], status='verified'))


def test_truncated_evidence_requires_uncertain_status(evidence):
    evidence.truncated_ids.add('result')
    with pytest.raises(ExtractionError, match='verified_tool_evidence_required'):
        validate(evidence, candidate(ids=['call', 'result'], status='verified'))


def test_litellm_json_object_transport_has_no_implicit_schema_fallback(monkeypatch):
    provider = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response()), finish_reason='stop')], usage=None)
    completion = Mock(return_value=provider)
    monkeypatch.setattr(litellm, 'completion', completion)
    model = LitellmModel('openai/test', 'https://example.test', 'fake')
    model.query_json([], EXTRACTION_SCHEMA, response_mode='json_object')
    assert completion.call_args.kwargs['response_format'] == {'type': 'json_object'}
    completion.side_effect = RuntimeError('unsupported schema')
    with pytest.raises(RuntimeError):
        model.query_json([], EXTRACTION_SCHEMA)
    assert completion.call_count == 2


@pytest.mark.parametrize('options', [{'max_output_tokens': 0}, {'max_response_chars': True}, {'timeout_seconds': float('inf')}, {'response_mode': 'text'}])
def test_configuration_validation(options):
    with pytest.raises(ValueError):
        ExtractionConfig(**options)


@pytest.mark.parametrize('raw', ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'])
def test_strict_json_rejects_duplicate_keys_and_non_json_constants(raw):
    with pytest.raises(ValueError):
        _strict_json(raw)
    assert _strict_json('{"nested":{"ok":true},"value":null}') == {'nested': {'ok': True}, 'value': None}


def test_shared_result_and_error_contracts_preserve_rejections_and_diagnostics():
    candidate = MemoryCandidate('Scoped claim', ['user'], 'user_stated')
    rejection = CandidateRejection(1, 'unknown_evidence_id', 'Rejected claim', 'verified', ['missing'], {'safe': True})
    result = ExtractionResult('Summary', [candidate])
    assert result.validation_status == 'valid'
    assert replace(result, rejected_candidates=[rejection]).validation_status == 'partial'
    assert replace(result, candidates=[], rejected_candidates=[rejection]).validation_status == 'rejected'
    with pytest.raises(FrozenInstanceError):
        candidate.content = 'Changed'
    usage = TokenUsage(100, 20, 120)
    error = ExtractionError('evidence_error', candidate_index=1, usage=usage, cost_usd=0.01, details={'safe': True})
    assert (error.code, error.candidate_index, error.usage, error.cost_usd, error.details) == (
        'evidence_error', 1, usage, 0.01, {'safe': True})
    assert Draft202012Validator(EXTRACTION_SCHEMA).is_valid({'rollout_summary': result.rollout_summary,
                                                           'candidates': [asdict(candidate)]})


@pytest.mark.parametrize('secret', ['sk-abcdefghijklmnopqrstuv012345', 'password=very-private-password',
    'Bearer private-bearer-credential', 'AKIA1234567890ABCDEF',
    '-----BEGIN PRIVATE KEY-----\nprivate-data\n-----END PRIVATE KEY-----',
    'https://user:privatepass@example.test/path'])
def test_shared_sensitivity_checks_cover_nested_content_and_keys(secret):
    assert _contains_sensitive({'nested': [{'content': secret}]}, ())
    assert _contains_sensitive({secret: 'value'}, ())
    assert secret not in json.dumps(_redact({'content': secret}, ()))


def test_redaction_preserves_identifiers_execution_metadata_and_original_input():
    secret = 'private\\token\nwith"quote'
    data = {'event_id': 'stable', 'content': json.dumps({'returncode': 1, 'api_key': secret, 'output': secret})}
    before = deepcopy(data)
    clean = _redact(data, (secret,))
    assert data == before and clean['event_id'] == 'stable'
    assert json.loads(clean['content']) == {'returncode': 1, 'api_key': '[REDACTED]', 'output': '[REDACTED]'}
    assert _contains_sensitive(json.loads(data['content']), (secret,))
    with pytest.raises(ExtractionError, match='sensitive_source_identifier'):
        _redact({'event_id': secret}, (secret,))
    with pytest.raises(ExtractionError, match='sensitive_source_field'):
        _redact({secret: 'value'}, (secret,))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1, True, 'private-key', None])
def test_invalid_usage_and_cost_cannot_leak_arbitrary_values(value):
    assert _cost(value) is None
    assert _usage(value) is None
    assert _usage(TokenUsage('private-key', -2, 120, True)) == TokenUsage(None, None, 120)
    assert _cost(0) == 0 and _cost(0.01) == 0.01


@pytest.mark.parametrize('status,category', [(401, 'authentication_error'), (429, 'rate_limit'),
    (502, 'provider_server_error'), (None, 'unknown'), (True, 'unknown'), (999, 'unknown')])
def test_unknown_adapter_exception_uses_only_valid_numeric_status(status, category):
    failure = RuntimeError('Private provider content')
    failure.status_code = status
    details = _model_failure_details(failure)
    assert details['category'] == category and details['exception_type'] == 'unknown'
    assert ('status_code' in details) == (type(status) is int and 100 <= status <= 599)
    assert 'Private provider content' not in json.dumps(details)


@pytest.mark.parametrize('error_type,category', [
    (litellm.Timeout, 'timeout'), (litellm.APIConnectionError, 'connection_error'),
    (litellm.AuthenticationError, 'authentication_error'), (litellm.PermissionDeniedError, 'permission_denied'),
    (litellm.RateLimitError, 'rate_limit'), (litellm.ContextWindowExceededError, 'context_window_exceeded'),
    (litellm.UnsupportedParamsError, 'unsupported_parameters'), (litellm.BadRequestError, 'invalid_request'),
    (litellm.NotFoundError, 'model_or_endpoint_not_found'), (litellm.ServiceUnavailableError, 'service_unavailable'),
    (litellm.InternalServerError, 'provider_server_error'),
])
def test_model_failure_categories_never_include_provider_body(error_type, category):
    options = ({'response': httpx.Response(403, request=httpx.Request('POST', 'https://example.test'))}
               if error_type is litellm.PermissionDeniedError else {})
    error = error_type(message='Private provider content', model='openai/test', llm_provider='openai', **options)
    details = _model_failure_details(error)
    assert details['category'] == category and details['exception_type'] == error_type.__name__
    assert details['status_code'] == error.status_code and details['hint']
    assert 'Private provider content' not in json.dumps(details)


@pytest.mark.parametrize('error,category', [(TimeoutError('private'), 'timeout'), (ConnectionError('private'), 'connection_error')])
def test_builtin_transport_errors_have_safe_diagnostics(error, category):
    details = _model_failure_details(error)
    assert details['category'] == category and 'private' not in json.dumps(details)


def test_litellm_json_request_remains_independent_without_tools_or_retries(monkeypatch):
    provider = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response(), tool_calls=None), finish_reason='stop')],
                               usage={'prompt_tokens': 50, 'completion_tokens': 10, 'total_tokens': 60},
                               _hidden_params={'response_cost': 0.002})
    completion = Mock(return_value=provider)
    monkeypatch.setattr(litellm, 'completion', completion)
    model = LitellmModel('openai/test', 'https://example.test', 'fake-key-123456789', max_output_tokens=999)
    result = model.query_json([], EXTRACTION_SCHEMA, max_output_tokens=4096, timeout_seconds=60)
    assert result.usage.total_tokens == 60 and result.cost_usd == 0.002
    completion.assert_called_once()
    kwargs = completion.call_args.kwargs
    assert kwargs['response_format']['type'] == 'json_schema'
    assert kwargs['response_format']['json_schema']['schema'] == EXTRACTION_SCHEMA
    assert 'tools' not in kwargs and kwargs['num_retries'] == 0
    assert kwargs['max_tokens'] == 4096 and kwargs['timeout'] == 60 and model.max_output_tokens == 999
