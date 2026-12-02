"""Failure-only snapshots from mocked LiteLLM boundary calls; never a live API."""

import json
import stat
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import litellm
import pytest

import repopilot.model_debug as debug_module
from repopilot.memory.consolidator import ConsolidationError, MemoryConsolidator
from repopilot.memory.extraction_agent.investigator import MemoryInvestigationAgent
from repopilot.memory.extraction_agent.investigation_protocol import DECISION_RESPONSE_SCHEMA
from repopilot.model import LitellmModel
from repopilot.model_debug import FailedModelRequests, capture_completion
from repopilot.session_log import read_events
from repopilot.storage import settings_path
from memory_test_support import project, run as run_coding
from test_memory_consolidator import record
from test_memory_investigator import CONFIG, finding, journal, report


KEY = 'private-debug-api-key'


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / 'debug-home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: home)
    return home


def configure(enabled=True):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'debug': {'capture_failed_model_requests': enabled}}))


def model():
    return LitellmModel('openai/test', 'https://example.invalid/v1', KEY)


def sdk_response(content, *, finish='stop', tool_calls=None):
    return litellm.ModelResponse(model='mock-only', choices=[{
        'index': 0, 'finish_reason': finish,
        'message': {'role': 'assistant', 'content': content, 'tool_calls': tool_calls},
    }], usage={'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120})


def load(path):
    return json.loads(Path(path).read_text())


def test_query_json_preserves_reasoning_details(monkeypatch):
    response = sdk_response('{}')
    response.usage.completion_tokens_details = {"reasoning_tokens": 13}
    monkeypatch.setattr(litellm, "completion", Mock(return_value=response))
    reply = model().query_json([], {})
    assert reply.reasoning_tokens == 13
    assert reply.usage.completion_tokens == 20 and reply.usage.total_tokens == 120


@pytest.mark.parametrize('kind', ['timeout', 'http400'])
def test_transport_failures_capture_exact_full_request_without_fabricating_response(monkeypatch, kind):
    configure()
    error = (litellm.Timeout(message='Timeout with ' + KEY, model='test', llm_provider='openai')
             if kind == 'timeout' else litellm.BadRequestError(
                 message='HTTP 400 Authorization: Bearer ' + KEY, model='test', llm_provider='openai'))
    completion = Mock(side_effect=error)
    monkeypatch.setattr(litellm, 'completion', completion)
    messages = [{'role': 'system', 'content': 'Full private source\n' + 'source line\n' * 10000}]
    before = deepcopy(messages)
    debug = FailedModelRequests('test_transport', model())
    with pytest.raises(type(error)) as caught:
        with debug.request(round=3, attempt=2):
            model().query_json(messages, {'type': 'object'}, max_output_tokens=777, timeout_seconds=13)
    assert caught.value is error and completion.call_count == 1 and messages == before
    snapshot = load(debug.paths[0])
    actual = deepcopy(completion.call_args.kwargs)
    actual['api_key'] = '[REDACTED]'
    assert snapshot['request'] == actual
    assert snapshot['response'] is None and not snapshot['response_received']
    assert snapshot['request']['messages'] == messages
    assert 'tools' not in snapshot['request'] and 'tool_choice' not in snapshot['request']
    assert snapshot['error']['exception_type'] == type(error).__name__
    assert snapshot['elapsed_seconds'] >= 0 and snapshot['investigation_round'] == 3 and snapshot['attempt_count'] == 2
    assert KEY not in Path(debug.paths[0]).read_text()
    assert stat.S_IMODE(Path(debug.paths[0]).stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(debug.paths[0]).parent.stat().st_mode) == 0o700
    assert snapshot['request']['max_tokens'] == 777 and snapshot['request']['timeout'] == 13


@pytest.mark.parametrize('enabled', [False, 'true', 1, None])
def test_disabled_or_non_boolean_opt_in_never_writes_or_changes_exception(monkeypatch, enabled):
    configure(enabled)
    error = TimeoutError('original')
    completion = Mock(side_effect=error)
    monkeypatch.setattr(litellm, 'completion', completion)
    debug = FailedModelRequests('disabled', model())
    with pytest.raises(TimeoutError) as caught:
        with debug.request():
            model().query_json([], {})
    assert caught.value is error and debug.paths == []
    assert not (Path.home() / '.repopilot/debug').exists()


def test_absent_configuration_and_successful_call_do_not_create_snapshots(monkeypatch):
    monkeypatch.setattr(litellm, 'completion', Mock(return_value=sdk_response('{}')))
    for enabled in [False, True]:
        if enabled:
            configure()
        debug = FailedModelRequests('success', model())
        with debug.request():
            assert model().query_json([], {}).content == '{}'
        assert debug.paths == [] and not (Path.home() / '.repopilot/debug').exists()


@pytest.mark.parametrize('finish,tools', [('stop', None), ('tool_calls', [{
    'id': 'native-call', 'type': 'function', 'function': {'name': 'unexpected', 'arguments': '{"x":1}'}}])])
def test_invalid_decisions_keep_complete_sdk_response_usage_and_native_tool_calls(journal, monkeypatch, finish, tools):
    configure()
    response = sdk_response('INVALID_DECISION_RESPONSE', finish=finish, tool_calls=tools)
    completion = Mock(return_value=response)
    monkeypatch.setattr(litellm, 'completion', completion)
    result = MemoryInvestigationAgent(model(), replace(CONFIG, max_decision_repairs=0)).run(journal.write(), 't1')
    assert result['status'] == 'error' and result['stop_reason'] == 'invalid_model_decision'
    snapshot = load(result['debug_snapshot_paths'][0])
    assert snapshot['response'] == response.model_dump()
    assert snapshot['response']['choices'][0]['message']['content'] == 'INVALID_DECISION_RESPONSE'
    assert snapshot['response']['choices'][0]['finish_reason'] == finish
    assert snapshot['response']['choices'][0]['message']['tool_calls'] == tools
    assert snapshot['response']['usage']['total_tokens'] == 120
    assert snapshot['error']['exception_type'] == 'DecisionError'


def test_report_validation_failures_keep_each_actual_attempt_without_changing_requests_or_budgets(journal, monkeypatch):
    decision = report(finding('unobserved-event', 'unobserved-evidence', kind='user_preference', quote='UNSEEN'))
    calls = []

    def complete(**kwargs):
        calls.append(deepcopy(kwargs))
        return sdk_response(json.dumps(decision))

    monkeypatch.setattr(litellm, 'completion', complete)
    results, histories = [], []
    for enabled in [False, True]:
        configure(enabled)
        calls.clear()
        results.append(MemoryInvestigationAgent(model(), CONFIG).run(journal.write(), 't1'))
        histories.append(deepcopy(calls))
    assert histories[0] == histories[1] and len(histories[1]) == 3
    assert results[0]['usage'] == results[1]['usage']
    assert results[1]['stop_reason'] == 'report_evidence_validation_failed'
    assert 'debug_snapshot_paths' not in results[0]
    assert len(results[1]['debug_snapshot_paths']) == 3
    for index, path in enumerate(results[1]['debug_snapshot_paths'], 1):
        snapshot = load(path)
        expected = deepcopy(histories[1][index - 1]); expected['api_key'] = '[REDACTED]'
        assert snapshot['request'] == expected
        assert snapshot['phase'] == 'report_evidence_validation' and snapshot['attempt_count'] == index
        assert snapshot['investigation_round'] == index
        assert snapshot['error']['code'] == 'report_evidence_validation_failed'
        assert snapshot['error']['exception_type'] is None
        assert snapshot['response']['choices'][0]['message']['content'] == json.dumps(decision)
    assert 'debug_snapshot_paths' not in json.dumps(histories)


def test_repaired_decision_saves_only_failed_attempt(journal, monkeypatch):
    configure()
    completion = Mock(side_effect=[sdk_response('not JSON'), sdk_response(json.dumps(report()))])
    monkeypatch.setattr(litellm, 'completion', completion)
    result = MemoryInvestigationAgent(model(), CONFIG).run(journal.write(), 't1')
    assert result['status'] == 'complete' and len(result['debug_snapshot_paths']) == 1
    assert completion.call_count == 2
    assert load(result['debug_snapshot_paths'][0])['response']['choices'][0]['message']['content'] == 'not JSON'


@pytest.mark.parametrize('failure', ['timeout', 'http400', 'json', 'repaired_json'])
def test_consolidator_capture_preserves_existing_retry_outcomes_and_usage(monkeypatch, failure):
    configure()
    if failure == 'timeout':
        responses = [litellm.Timeout(message=KEY, model='test', llm_provider='openai')]
    elif failure == 'http400':
        responses = [litellm.BadRequestError(message=KEY, model='test', llm_provider='openai')]
    else:
        responses = [sdk_response('not JSON'), sdk_response('{"operations":[]}' if failure == 'repaired_json' else 'bad JSON')]
    completion = Mock(side_effect=responses)
    monkeypatch.setattr(litellm, 'completion', completion)
    consolidator = MemoryConsolidator(model())
    if failure == 'repaired_json':
        result = consolidator.consolidate([record()], [])
        assert result.operations == [] and result.usage.total_tokens == 240
    else:
        with pytest.raises(ConsolidationError):
            consolidator.consolidate([record()], [])
    expected = 1 if failure in ('timeout', 'http400', 'repaired_json') else 2
    assert len(consolidator.debug_snapshot_paths) == expected
    assert completion.call_count == len(responses)
    for index, path in enumerate(consolidator.debug_snapshot_paths, 1):
        data = load(path)
        assert data['stage'] == 'memory_consolidator' and data['attempt_count'] == index
        assert data['investigation_round'] is None
        if failure in ('timeout', 'http400'):
            assert data['response'] is None and data['error']['exception_type'] in ('Timeout', 'BadRequestError')
        else:
            assert data['response']['choices'][0]['message']['content'] == responses[index - 1].choices[0].message.content
    assert 'debug_snapshot_paths' not in json.dumps([call.kwargs for call in completion.call_args_list])


@pytest.mark.parametrize('stage', ['investigate', 'consolidate'])
def test_session_logs_reference_snapshots_without_repeating_prompts_or_responses(project, monkeypatch, stage):
    configure()
    response_marker = 'PRIVATE_INVALID_MODEL_RESPONSE'

    def complete(**kwargs):
        if 'response_format' not in kwargs:
            return sdk_response('Coding complete')
        schema = kwargs['response_format']['json_schema']['schema']
        if schema == DECISION_RESPONSE_SCHEMA:
            if stage == 'investigate':
                return sdk_response(response_marker)
            user = json.loads(kwargs['messages'][1]['content'])['confirmed_user_requests'][0]
            decision = report(finding(user['event_id'], user['evidence_id'], kind='user_preference',
                                      quote='preserve configuration', content='Architecture: preserve configuration.'))
            return sdk_response(json.dumps(decision))
        raise litellm.BadRequestError(message='HTTP 400 ' + KEY, model='test', llm_provider='openai')

    monkeypatch.setattr(litellm, 'completion', complete)
    coding_model, _, result = run_coding(project, model(), task='Always preserve configuration files.')
    pipeline = [event['record'] for event in read_events(coding_model.log) if event['type'] == 'memory_pipeline'][-1]
    diagnostic = pipeline['extraction_input']['investigation'] if stage == 'investigate' else pipeline['consolidation']
    assert result.status == 'submitted' and pipeline['status'] == 'error'
    assert pipeline['stage'] == stage
    assert diagnostic['debug_snapshot_paths'] and all(Path(p).is_file() for p in diagnostic['debug_snapshot_paths'])
    assert response_marker not in json.dumps(pipeline)
    assert 'Decision JSON Schema:' not in json.dumps(pipeline) and 'Output JSON Schema:' not in json.dumps(pipeline)
    assert KEY not in json.dumps(pipeline)


def test_all_actual_kwargs_auth_headers_cookies_and_embedded_json_are_redacted_without_mutation():
    configure()
    params = {'model': 'test', 'api_key': KEY, 'messages': [
        {'role': 'user', 'content': json.dumps({'api_key': 'tiny-key', 'Cookie': 'session=abc-cookie; other=zxy-cookie'})},
        {'role': 'user', 'content': 'code stays complete; tiny-key abc-cookie zxy-cookie auth-small'}],
        'tools': [{'type': 'function', 'function': {'name': 'tool', 'parameters': {}}}],
        'tool_choice': 'auto', 'extra_headers': {'Authorization': 'Bearer auth-small', 'Cookie': 'session=abc-cookie'},
        'response_format': {'type': 'json_object'}, 'max_tokens': 123, 'timeout': 9, 'temperature': 0.25}
    before = deepcopy(params)
    completion = Mock(side_effect=ValueError('Cookie: session=abc-cookie\nAuthorization: Bearer auth-small'))
    debug = FailedModelRequests('redaction', model())
    with pytest.raises(ValueError):
        with debug.request():
            capture_completion(completion, **params)
    text = Path(debug.paths[0]).read_text()
    for secret in [KEY, 'tiny-key', 'abc-cookie', 'zxy-cookie', 'auth-small']:
        assert secret not in text
    data = load(debug.paths[0])
    assert params == before and completion.call_args.kwargs == before
    assert data['request']['tools'] == before['tools'] and data['request']['tool_choice'] == 'auto'
    assert data['request']['temperature'] == 0.25 and data['request']['timeout'] == 9
    assert 'code stays complete' in data['request']['messages'][1]['content']


def test_snapshot_io_failure_never_masks_original_error(monkeypatch):
    configure()
    error = TimeoutError('original error')
    completion = Mock(side_effect=error)
    monkeypatch.setattr(litellm, 'completion', completion)
    monkeypatch.setattr(debug_module, '_save', Mock(side_effect=OSError('disk full')))
    debug = FailedModelRequests('io_failure', model())
    with pytest.raises(TimeoutError) as caught:
        with debug.request():
            model().query_json([], {})
    assert caught.value is error and debug.paths == [] and completion.call_count == 1


def test_retention_is_bounded_and_does_not_remove_unrelated_files(monkeypatch):
    configure()
    monkeypatch.setattr(debug_module, 'MAX_SNAPSHOTS', 3)
    directory = Path.home() / '.repopilot/debug/model-errors'
    directory.mkdir(parents=True)
    unrelated = directory / 'keep.json'; unrelated.write_text('user data')
    for _ in range(5):
        debug = FailedModelRequests('retention', model())
        with pytest.raises(TimeoutError):
            with debug.request():
                capture_completion(Mock(side_effect=TimeoutError()), messages=[], api_key=KEY)
    assert len(list(directory.glob('model-error-*.json'))) == 3
    assert unrelated.read_text() == 'user data'


@pytest.mark.parametrize('component', ['debug', 'model-errors'])
def test_snapshot_directory_symlinks_are_rejected_without_changing_outcome(tmp_path, component):
    configure()
    root = Path.home() / '.repopilot'
    outside = tmp_path / 'outside'; outside.mkdir()
    if component == 'debug':
        (root / 'debug').symlink_to(outside, target_is_directory=True)
    else:
        (root / 'debug').mkdir()
        (root / 'debug/model-errors').symlink_to(outside, target_is_directory=True)
    debug = FailedModelRequests('symlink', model())
    with pytest.raises(TimeoutError):
        with debug.request():
            capture_completion(Mock(side_effect=TimeoutError()), messages=[])
    assert debug.paths == [] and list(outside.iterdir()) == []


def test_second_attempt_timeout_does_not_reuse_previous_response(journal, monkeypatch):
    configure()
    monkeypatch.setattr(litellm, 'completion', Mock(side_effect=[
        sdk_response('not JSON'), litellm.Timeout(message='timeout', model='test', llm_provider='openai')]))
    result = MemoryInvestigationAgent(model(), CONFIG).run(journal.write(), 't1')
    assert result['stop_reason'] == 'model_request_failed'
    first, second = map(load, result['debug_snapshot_paths'])
    assert first['response_received'] and first['response']['choices'][0]['message']['content'] == 'not JSON'
    assert second['response'] is None and not second['response_received'] and second['attempt_count'] == 2
    assert len(second['request']['messages']) == len(first['request']['messages']) + 1


def test_response_adapter_failure_retains_the_received_sdk_response(monkeypatch):
    configure()
    response = sdk_response('unexpected structure')
    response.choices = []
    monkeypatch.setattr(litellm, 'completion', Mock(return_value=response))
    debug = FailedModelRequests('adapter_failure', model())
    with pytest.raises(IndexError):
        with debug.request():
            model().query_json([], {})
    snapshot = load(debug.paths[0])
    assert snapshot['response_received'] and snapshot['response'] == response.model_dump()
    assert snapshot['error']['exception_type'] == 'IndexError' and snapshot['phase'] == 'response_validation'


def test_consolidation_debug_does_not_change_actual_repair_messages_or_accounting(monkeypatch):
    from test_memory_consolidator import NOW
    histories, results = [], []
    for enabled in [False, True]:
        configure(enabled)
        completion = Mock(side_effect=[sdk_response('not JSON'), sdk_response('{"operations":[]}' )])
        monkeypatch.setattr(litellm, 'completion', completion)
        results.append(MemoryConsolidator(model()).consolidate([record()], [], as_of=NOW))
        histories.append([deepcopy(call.kwargs) for call in completion.call_args_list])
    assert histories[0] == histories[1] and results[0] == results[1]
    assert 'debug_snapshot_paths' not in json.dumps(histories)


def test_custom_auth_headers_and_encoded_credential_echoes_are_redacted():
    from urllib.parse import quote
    configure()
    secret = 'private/key?value=abc'
    escaped = quote(secret, safe='').replace('%2F', '%2f').replace('%3F', '%3f').replace('%3D', '%3d')
    debug = FailedModelRequests('custom_auth', model())
    with pytest.raises(ValueError):
        with debug.request():
            capture_completion(Mock(side_effect=ValueError(escaped)), messages=[],
                               extra_headers={'X-Auth-Token': secret, 'X-API-Key': 'short-header-key'})
    text = Path(debug.paths[0]).read_text()
    assert secret not in text and escaped not in text and 'short-header-key' not in text


def test_explicit_debug_home_uses_the_same_settings_and_storage_root(tmp_path, monkeypatch):
    explicit = tmp_path / 'explicit-home'
    (explicit / '.repopilot').mkdir(parents=True)
    (explicit / '.repopilot/settings.json').write_text('{"debug":{"capture_failed_model_requests":true}}')
    monkeypatch.setattr(litellm, 'completion', Mock(side_effect=TimeoutError('original')))
    consolidator = MemoryConsolidator(model(), debug_home=explicit)
    with pytest.raises(ConsolidationError):
        consolidator.consolidate([record()], [])
    assert len(consolidator.debug_snapshot_paths) == 1
    assert Path(consolidator.debug_snapshot_paths[0]).is_relative_to(explicit)
    assert not (Path.home() / '.repopilot/debug').exists()


def test_credentials_in_plaintext_message_headers_are_scrubbed_from_other_echoes():
    configure()
    debug = FailedModelRequests('message_headers', model())
    with pytest.raises(ValueError):
        with debug.request():
            capture_completion(Mock(side_effect=ValueError('plain-cookie plain-auth plain-password')), messages=[
                {'role': 'user', 'content': 'Cookie: session=plain-cookie\nAuthorization: Bearer plain-auth\npassword=plain-password'},
                {'role': 'assistant', 'content': 'plain-cookie plain-auth plain-password; source retained'},
            ])
    text = Path(debug.paths[0]).read_text()
    assert not any(secret in text for secret in ['plain-cookie', 'plain-auth', 'plain-password'])
    assert 'source retained' in text


def test_cookie_maps_and_nested_auth_containers_are_not_leaked_by_error_echoes():
    configure()
    debug = FailedModelRequests('cookie_map', model())
    with pytest.raises(ValueError):
        with debug.request():
            capture_completion(Mock(side_effect=ValueError('cookie-map-value nested-auth-value')), messages=[],
                               cookies={'session': 'cookie-map-value'},
                               authentication={'Authorization': 'nested-auth-value'},
                               extra_headers={'Authorization': {'value': 'nested-auth-value'}, 'Proxy-Authorization': 'Bearer '})
    text = Path(debug.paths[0]).read_text()
    assert 'cookie-map-value' not in text and 'nested-auth-value' not in text
    assert load(debug.paths[0])['request']['cookies'] == '[REDACTED]'
