import json
import unittest
from unittest.mock import patch
from lyric_agent.agent import describe_args
from lyric_agent.providers import OllamaModel, ProviderError

TAGS = {'models': [{'name': 'qwen3:14b'}]}


def reply(message, prompt=100, out=20):
    return {'message': message, 'prompt_eval_count': prompt, 'eval_count': out}


class OllamaAdapterTests(unittest.TestCase):
    def model(self):
        return OllamaModel('qwen3:14b', 'Qwen3 14B')

    @patch('lyric_agent.providers.request_json')
    def test_tool_calls_round_trip_in_openai_shape(self, request):
        request.side_effect = [TAGS, reply({'role': 'assistant', 'content': '<think>hmm</think>',
                                             'tool_calls': [{'function': {'name': 'search_lyrics',
                                                                          'arguments': {'title': 'Ashke', 'artist': 'Karan Aujla'}}}]})]
        history = [{'role': 'system', 'content': 'sys'},
                   {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function',
                    'function': {'name': 'validate_lyrics', 'arguments': '{}'}}]},
                   {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"ok": true}'}]
        message, usage = self.model().complete(history, [{'type': 'function', 'function': {'name': 'search_lyrics'}}])
        sent = request.call_args.kwargs['payload']
        self.assertEqual(request.call_args.args[0], 'http://127.0.0.1:11434/api/chat')
        self.assertEqual(sent['options']['num_ctx'], 16384)
        self.assertFalse(sent['think'])
        self.assertEqual(sent['messages'][1]['tool_calls'][0]['function']['arguments'], {})
        self.assertEqual(sent['messages'][1]['content'], '')
        self.assertEqual(sent['messages'][2], {'role': 'tool', 'content': '{"ok": true}', 'tool_name': 'validate_lyrics'})
        call = message['tool_calls'][0]
        self.assertTrue(call['id'].startswith('call_'))
        self.assertEqual(json.loads(call['function']['arguments']), {'title': 'Ashke', 'artist': 'Karan Aujla'})
        self.assertIsNone(message['content'])  # thinking text stripped
        self.assertEqual(usage['total_tokens'], 120)

    @patch('lyric_agent.providers.request_json')
    def test_runtime_without_think_switch_is_retried_once(self, request):
        request.side_effect = [TAGS, ProviderError('Provider returned HTTP 400.'), reply({'role': 'assistant', 'content': 'Done.'})]
        model = self.model()
        message, _ = model.complete([{'role': 'user', 'content': 'hi'}], [])
        self.assertEqual(message['content'], 'Done.')
        self.assertNotIn('think', request.call_args.kwargs['payload'])
        self.assertFalse(model._think)

    @patch('lyric_agent.providers.request_json')
    def test_timeouts_are_not_retried(self, request):
        request.side_effect = [TAGS, ProviderError('Provider connection or response failed (TimeoutError).')]
        with self.assertRaises(ProviderError):
            self.model().complete([{'role': 'user', 'content': 'hi'}], [])
        self.assertEqual(request.call_count, 2)

    @patch('lyric_agent.providers.request_json', side_effect=ProviderError('Provider connection or response failed (URLError).'))
    def test_unavailable_runtime_is_reported_clearly(self, request):
        model = self.model()
        self.assertFalse(model.configured)
        with self.assertRaisesRegex(ProviderError, 'ollama pull qwen3:14b'):
            model.complete([], [])

    @patch('lyric_agent.providers.request_json', return_value={'models': [{'name': 'gemma4:12b'}]})
    def test_missing_model_tag_is_not_configured(self, request):
        self.assertFalse(self.model().configured)


class AgentModelTests(unittest.TestCase):
    def test_tool_events_carry_argument_summaries_and_slow_models_get_more_time(self):
        import copy, tempfile
        from pathlib import Path
        from lyric_agent.agent import Agent
        from lyric_agent.core import Store, DEMO_RECORD, DEMO_TRANSLATIONS

        class Lyrics:
            def fetch(self, record_id):
                return copy.deepcopy(DEMO_RECORD)

        class Slow:
            name, time_scale = 'ollama/test', 6
            steps = iter([('fetch_lyrics', {'record_id': 1}), ('validate_lyrics', {'record_id': 1}),
                          ('validate_translation', {'translations': DEMO_TRANSLATIONS}),
                          ('save_translation', {'translations': DEMO_TRANSLATIONS})])

            def complete(self, messages, tools, tool_choice='auto'):
                name, args = next(self.steps)
                return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': name, 'type': 'function',
                        'function': {'name': name, 'arguments': json.dumps(args)}}]}, {}
        events = []
        clock = iter([0, 0] + [1000] * 50)  # 1000 s elapsed: over Azure's 240 s budget, under 6 x 240
        with tempfile.TemporaryDirectory() as temp, patch('lyric_agent.agent.time.monotonic', lambda: next(clock)):
            artifact = Agent(Slow(), Lyrics(), Store(Path(temp) / 't.sqlite'), events.append).run(1, 'Spanish')
        self.assertEqual(artifact['model'], 'ollama/test')
        # Stray arguments to argument-free tools are ignored rather than costing a retry.
        self.assertFalse([e for e in events if e['kind'] == 'tool_result' and e['ok'] is False])
        calls = [e for e in events if e['kind'] == 'tool']
        self.assertEqual(calls[2]['args'], {'translations': '4 item(s)'})


class LanguageSupportTests(unittest.TestCase):
    def test_qwen3_offers_its_official_languages_only(self):
        from lyric_agent.languages import LANGUAGES, languages_for_tag
        qwen = languages_for_tag('qwen3:8b')
        self.assertNotIn('Punjabi (Shahmukhi)', qwen)
        self.assertIn('Punjabi (Gurmukhi)', qwen)
        self.assertEqual(len(qwen), len(LANGUAGES) - 1)
        self.assertEqual(languages_for_tag('llama3:8b'), list(LANGUAGES))
        self.assertEqual(languages_for_tag('gemma4:12b'), list(LANGUAGES))  # all 39 passed a direct script test
        self.assertEqual(OllamaModel('qwen3:8b', 'Qwen3 8B').languages, qwen)

    def test_script_check_catches_stray_chinese_and_wrong_scripts_only(self):
        from lyric_agent.languages import script_problem
        self.assertIn('Chinese', script_problem('ਮੈਂ ਸਿੱਧਾ ਚੱਲਦਾ ਹਾਂ, ਕ从ੜਾ ਨਹੀਂ।', 'Punjabi (Gurmukhi)'))
        self.assertIn('Gurmukhi script instead', script_problem('ਮੈਂ ਚੱਲਦਾ ਹਾਂ', 'Punjabi (Shahmukhi)'))
        self.assertIn('Gurmukhi script instead', script_problem('ਸਾਡੇ ਕੰਮ ਕਾਲ਼ੇ', 'English'))  # left untranslated
        # Real Qwen3 8B output for Ashke: transliterated, not translated.
        self.assertIn('transliteration', script_problem('Sādē kamm kālē, tērīāṁ gallōṁ de uttē lālīāṁ', 'English'))
        self.assertIsNone(script_problem('Jeśli mnie kochasz, zostań', 'Polish'))
        for text, target in [('Uh', 'Punjabi (Gurmukhi)'), ('"ਹਾਂ, baby, you so fire"', 'Punjabi (Gurmukhi)'),
                             ('Je traverse le manque', 'French'), ('我爱你', 'Chinese (Simplified)'),
                             ('東京にいる', 'Japanese'), ('Sidhu Moose Wala ਦਾ ਗੀਤ', 'Punjabi (Gurmukhi)')]:
            self.assertIsNone(script_problem(text, target), text)

    def test_validator_reports_script_errors_by_line(self):
        from lyric_agent.core import validate_translation
        lines = [{'id': 'L001'}, {'id': 'L002'}]
        rows = [{'id': 'L001', 'translation': 'Bonjour'}, {'id': 'L002', 'translation': 'Hey, 君'}]
        self.assertEqual(validate_translation(lines, rows), [])  # structural only without a target
        errors = validate_translation(lines, rows, 'French')
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith('L002 contains Chinese'))


class TraceTests(unittest.TestCase):
    def test_arguments_are_summarised_for_display(self):
        summary = describe_args({'title': 'Ashke', 'translations': [{}] * 46, 'lyrics_record_id': 7,
                                 'query': 'x' * 120, 'match_lyrics_record_id': None, 'nested': {'a': 1}})
        self.assertEqual(summary['translations'], '46 item(s)')
        self.assertEqual(summary['lyrics_record_id'], 7)
        self.assertEqual(len(summary['query']), 78)
        self.assertIsNone(summary['match_lyrics_record_id'])
        self.assertEqual(summary['nested'], 'dict')
        self.assertEqual(describe_args(None), {})


if __name__ == '__main__':
    unittest.main()
