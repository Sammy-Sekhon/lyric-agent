import copy
import json
import tempfile
import unittest
from pathlib import Path
from lyric_agent.core import DEMO_RECORD, DEMO_TRANSLATIONS, Store
from lyric_agent.romanize import Romanizer, needs_romanization, romanization_items, validate_romanization

PUNJABI = {'id': 'pa-1', 'provider': 'fixture', 'trackName': 'Ashke', 'artistName': 'Sample', 'albumName': '',
           'duration': 24, 'source_url': None,
           'syncedLyrics': '[00:02.00]ਤੇਰੇ ਬਿਨਾ\n[00:07.00]Baby ਦਿਲ ਨੂੰ\n[00:12.00]Okay okay\n[00:18.00]'}
TO_HINDI = [{'id': 'L001', 'translation': 'तेरे बिना'}, {'id': 'L002', 'translation': 'बेबी, दिल को'},
            {'id': 'L003', 'translation': 'Okay okay'}]
GOOD = [{'id': 'L001', 'text': 'tere bina'}, {'id': 'L001-t', 'text': 'tere bina'},
        {'id': 'L002', 'text': 'Baby dil nu'}, {'id': 'L002-t', 'text': 'baby, dil ko'}]


class Scripted:
    name = 'scripted'

    def __init__(self, steps):
        self.steps, self.calls = iter(steps), 0

    def complete(self, messages, tools, tool_choice='auto'):
        self.calls += 1
        self.messages = copy.deepcopy(messages)
        step = next(self.steps)
        if isinstance(step, str):
            return {'role': 'assistant', 'content': step}, {}
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(messages)), 'type': 'function',
                'function': {'name': step[0], 'arguments': json.dumps(step[1])}}]}, {'total_tokens': 7}


class RomanizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / 't.sqlite')
        self.artifact = self.store.save(PUNJABI, 'Hindi', 'm', TO_HINDI)

    def tearDown(self):
        self.temp.cleanup()

    def test_only_non_latin_lines_and_translations_are_sent(self):
        self.assertTrue(needs_romanization('Baby ਦਿਲ'))
        self.assertFalse(needs_romanization('Tití me preguntó — ¿sí?'))
        self.assertFalse(needs_romanization("Oh, Seya, j'te ress\u0435ns"))  # look-alike Cyrillic е inside a French word
        self.assertTrue(needs_romanization('I love 你'))
        self.assertEqual([i['id'] for i in romanization_items(self.artifact)], ['L001', 'L001-t', 'L002', 'L002-t'])
        latin = self.store.save(DEMO_RECORD, 'Spanish', 'm', DEMO_TRANSLATIONS)
        self.assertEqual(romanization_items(latin), [])

    def test_validation(self):
        items = romanization_items(self.artifact)
        self.assertEqual(validate_romanization(items, GOOD), [])
        self.assertIn('Missing ids: L002-t', validate_romanization(items, GOOD[:3])[0])
        self.assertIn('given order', validate_romanization(items, GOOD[::-1])[0])
        still = [dict(GOOD[0], text='tere ਬਿਨਾ')] + GOOD[1:]
        self.assertIn('Gurmukhi letters', validate_romanization(items, still)[0])
        self.assertIn('empty', validate_romanization(items, [dict(GOOD[0], text=' … ')] + GOOD[1:])[0])
        self.assertTrue(validate_romanization(items, GOOD + [{'id': 'L009', 'text': 'x'}]))
        self.assertTrue(validate_romanization(items, 'nope'))

    def test_styles(self):
        items = romanization_items(self.artifact)
        precise = [dict(GOOD[0], text='tērē binā')] + GOOD[1:]
        self.assertEqual(validate_romanization(items, precise, 'transliterated'), [])
        self.assertIn('remove the diacritics (ā ē)', validate_romanization(items, precise, 'romanized')[0])
        chinese = [{'id': 'L001', 'text': '我爱你'}]
        self.assertEqual(validate_romanization(chinese, [{'id': 'L001', 'text': 'wǒ ài nǐ'}], 'romanized'), [])
        spanish = [{'id': 'L001', 'text': 'Tití ਦਿਲ'}]  # accents already in the source line are fine
        self.assertEqual(validate_romanization(spanish, [{'id': 'L001', 'text': 'Tití dil'}], 'romanized'), [])
        model = Scripted([('validate_romanization', {'romanizations': precise}), ('save_romanization', {})])
        Romanizer(model, self.store).run(self.artifact, 'transliterated')
        self.assertIn('ISO 15919', model.messages[0]['content'])
        Romanizer(Scripted([('validate_romanization', {'romanizations': GOOD}), ('save_romanization', {})]),
                  self.store).run(self.artifact, 'romanized')
        saved = self.store.get(self.artifact['id'])['romanization']
        self.assertEqual((saved['transliterated']['original']['L001'], saved['romanized']['original']['L001']),
                         ('tērē binā', 'tere bina'))  # both styles kept side by side
        with self.assertRaises(ValueError):
            Romanizer(Scripted([]), self.store).run(self.artifact, 'pig-latin')

    def test_agent_validates_then_saves_onto_the_translation(self):
        bad = [dict(GOOD[0], text='ਤੇਰੇ bina')] + GOOD[1:]
        model = Scripted([('save_romanization', {}), ('validate_romanization', {'romanizations': bad}),
                          ('validate_romanization', {'romanizations': GOOD}), ('save_romanization', {})])
        events = []
        result = Romanizer(model, self.store, events.append).run(self.artifact)
        self.assertEqual(result['original'], {'L001': 'tere bina', 'L002': 'Baby dil nu'})
        self.assertEqual(result['translation'], {'L001': 'tere bina', 'L002': 'baby, dil ko'})
        saved = self.store.get(self.artifact['id'])
        self.assertEqual(saved['romanization']['romanized']['original']['L001'], 'tere bina')
        self.assertEqual(saved['lines'], self.artifact['lines'])  # lyrics and translation untouched
        failures = [e['message'] for e in events if e['kind'] == 'tool_result' and not e['ok']]
        self.assertEqual(failures[0], 'Validate the romanization successfully before saving.')
        request = json.loads(model.messages[1]['content'])
        self.assertEqual([i['id'] for i in request['items']], ['L001', 'L001-t', 'L002', 'L002-t'])

    def test_validated_romanization_is_kept_when_the_model_forgets_to_save(self):
        model = Scripted([('validate_romanization', {'romanizations': GOOD}), 'Done!'])
        Romanizer(model, self.store).run(self.artifact)
        self.assertIn('romanization', self.store.get(self.artifact['id']))

    def test_failures_save_nothing(self):
        with self.assertRaisesRegex(ValueError, 'stopped without'):
            Romanizer(Scripted(['Here you go', 'tere bina']), self.store).run(self.artifact)
        self.assertNotIn('romanization', self.store.get(self.artifact['id']))
        latin = self.store.save(DEMO_RECORD, 'Spanish', 'm', DEMO_TRANSLATIONS)
        with self.assertRaisesRegex(ValueError, 'nothing to romanize'):
            Romanizer(Scripted([]), self.store).run(latin)


if __name__ == '__main__':
    unittest.main()
