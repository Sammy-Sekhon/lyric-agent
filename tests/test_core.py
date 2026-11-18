import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lyric_agent.core import parse_lyrics, validate_translation, active_line, Store, DEMO_RECORD, DEMO_TRANSLATIONS
from lyric_agent.agent import Agent
from lyric_agent.providers import AzureModel, ProviderError


class CoreTests(unittest.TestCase):
    def test_boundaries_and_instrumental_gaps(self):
        lines, timing = parse_lyrics(DEMO_RECORD)
        self.assertEqual(timing, 'timed')
        for t, expected in [(0,None),(2,'L001'),(7,'L002'),(22.99,'L004'),(23,None)]:
            self.assertEqual(active_line(lines,t), expected)

    def test_repeated_tags_and_offset(self):
        r = dict(DEMO_RECORD, syncedLyrics='[offset:500]\n[00:01.00][00:04.00]Again\n[00:06.00]')
        lines, _ = parse_lyrics(r)
        self.assertEqual([l['start'] for l in lines],[1.5,4.5])
        self.assertEqual(lines[-1]['end'],6.5)

    def test_same_timestamp_preserves_both_lines(self):
        r = dict(DEMO_RECORD, syncedLyrics='[00:01.00]First\n[00:01.00]Second')
        self.assertEqual(parse_lyrics(r)[0][0]['original'],'First\nSecond')

    def test_untimed_fallback_does_not_invent_times(self):
        r = dict(DEMO_RECORD, syncedLyrics=None, plainLyrics='First\n\nSecond')
        lines, timing = parse_lyrics(r)
        self.assertEqual(timing,'untimed')
        self.assertTrue(all(l['start'] is None and l['end'] is None for l in lines))

    def test_invalid_timing_and_missing_lyrics(self):
        for record in [dict(DEMO_RECORD,duration=float('nan')),dict(DEMO_RECORD,syncedLyrics='[01:00.00]Too late'),dict(DEMO_RECORD,syncedLyrics='',plainLyrics='')]:
            with self.assertRaises(ValueError): parse_lyrics(record)

    def test_missing_duplicate_and_reordered_ids_rejected(self):
        lines,_=parse_lyrics(DEMO_RECORD)
        for rows in [DEMO_TRANSLATIONS[:-1],DEMO_TRANSLATIONS[::-1],DEMO_TRANSLATIONS+[DEMO_TRANSLATIONS[0]],[],[None]]:
            self.assertTrue(validate_translation(lines, rows))

    def test_storage_round_trip_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite')
            a=store.save(DEMO_RECORD,'Spanish','model-a',DEMO_TRANSLATIONS)
            self.assertEqual(store.get(a['id']),a)
            self.assertEqual(store.save(DEMO_RECORD,'Spanish','model-a',DEMO_TRANSLATIONS)['id'],a['id'])
            self.assertNotEqual(store.save(DEMO_RECORD,'Spanish','model-b',DEMO_TRANSLATIONS)['id'],a['id'])
            self.assertEqual(len(store.list()),2)
            with self.assertRaises(ValueError):store.save(DEMO_RECORD,'Spanish','model-a',[])


class FakeLyrics:
    def fetch(self, record_id): return copy.deepcopy(DEMO_RECORD)


class ScriptedModel:
    name='scripted-test-model'
    def __init__(self, steps): self.steps=iter(steps);self.messages=[]
    def complete(self,messages,tools):
        self.messages=copy.deepcopy(messages)
        step=next(self.steps)
        if isinstance(step,str):  # a plain-text reply with no tool call
            return {'role':'assistant','content':step}, {'total_tokens':5}
        name,args=step
        return {'role':'assistant','content':None,'tool_calls':[{'id':str(len(messages)),'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}, {'total_tokens':10}


class AgentTests(unittest.TestCase):
    def test_agent_repairs_validation_and_saves(self):
        bad=DEMO_TRANSLATIONS[:-1]
        model=ScriptedModel([('fetch_lyrics',{}),('validate_lyrics',{}),('validate_translation',{'translations':bad}),('save_translation',{'translations':bad}),('validate_translation',{'translations':DEMO_TRANSLATIONS}),('save_translation',{'translations':DEMO_TRANSLATIONS})])
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite');events=[]
            result=Agent(model,FakeLyrics(),store,events.append).run(1,'Spanish')
            self.assertEqual(len(result['lines']),4)
            self.assertTrue(any(e.get('ok') is False for e in events))
            self.assertEqual(len(store.list()),1)

    def test_changed_translation_cannot_bypass_validation(self):
        changed=copy.deepcopy(DEMO_TRANSLATIONS);changed[0]['translation']='Changed'
        steps=[('fetch_lyrics',{}),('validate_lyrics',{}),('validate_translation',{'translations':DEMO_TRANSLATIONS})]+[('save_translation',{'translations':changed})]*9
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite')
            with self.assertRaisesRegex(ValueError,'12-turn'):
                Agent(ScriptedModel(steps),FakeLyrics(),store).run(1,'Spanish')
            self.assertEqual(store.list(),[])

    def test_unknown_tools_are_rejected_and_budgeted(self):
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite');events=[]
            with self.assertRaisesRegex(ValueError,'12-turn'):
                Agent(ScriptedModel([('shell',{'command':'anything'})]*12),FakeLyrics(),store,events.append).run(1,'Spanish')
            self.assertEqual(store.list(),[])
            self.assertTrue(any(e.get('message')=='Unknown tool.' for e in events))

    def test_save_reuses_the_validated_translation_and_lyrics_are_sent_once(self):
        steps=[('save_translation',{}),('fetch_lyrics',{}),('validate_lyrics',{}),
               ('validate_translation',{'translations':DEMO_TRANSLATIONS}),('save_translation',{})]
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite');events=[];model=ScriptedModel(steps)
            result=Agent(model,FakeLyrics(),store,events.append).run(1,'Spanish')
        self.assertEqual([l['translation'] for l in result['lines']],[t['translation'] for t in DEMO_TRANSLATIONS])
        self.assertEqual(events[2]['message'],'Validate the source lyrics first.')  # save before anything else
        tool_results=[json.loads(m['content']) for m in model.messages if m['role']=='tool']
        fetched,validated=tool_results[1],tool_results[2]
        self.assertNotIn('syncedLyrics',fetched)
        self.assertNotIn('plainLyrics',fetched)
        self.assertEqual(validated['lines'][0],{'id':'L001','text':'The morning rests against my window'})
        self.assertNotIn(' ',next(m['content'] for m in model.messages if m['role']=='tool' and 'line_count' in m['content']).split('"text"')[0])

    def test_validated_translation_is_saved_when_the_model_stops_without_saving(self):
        steps=[('fetch_lyrics',{}),('validate_lyrics',{}),('validate_translation',{'translations':DEMO_TRANSLATIONS}),
               'The translation has been successfully validated and saved.']
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.sqlite');events=[]
            result=Agent(ScriptedModel(steps),FakeLyrics(),store,events.append).run(1,'Spanish')
            self.assertEqual(len(store.list()),1)
        self.assertEqual(result['lines'][0]['translation'],DEMO_TRANSLATIONS[0]['translation'])
        self.assertTrue(any('without calling save_translation' in e['message'] for e in events))

    def test_early_stop_reminder_names_the_next_tool(self):
        steps=[('fetch_lyrics',{}),('validate_lyrics',{}),'Here is the translation: ...','Done.']
        with tempfile.TemporaryDirectory() as temp:
            model=ScriptedModel(steps)
            with self.assertRaisesRegex(ValueError,'Agent stopped without saving'):
                Agent(model,FakeLyrics(),Store(Path(temp)/'test.sqlite')).run(1,'Spanish')
        reminder=model.messages[-1]['content']
        self.assertIn('validate_translation with one translation for every line ID from L001 to L004',reminder)

    @patch.dict('os.environ',{'AZURE_OPENAI_ENDPOINT':'https://example.openai.azure.com','AZURE_OPENAI_API_KEY':'test-only','AZURE_OPENAI_DEPLOYMENT':'my-luna'})
    @patch('lyric_agent.providers.request_json')
    def test_azure_contract_uses_deployment_and_luna_tool_setting(self, request):
        request.return_value={'choices':[{'message':{'role':'assistant','content':'ok'}}]}
        AzureModel().complete([],[])
        args,kwargs=request.call_args
        self.assertEqual(args[0],'https://example.openai.azure.com/openai/v1/chat/completions')
        self.assertEqual(kwargs['payload']['model'],'my-luna')
        self.assertEqual(kwargs['payload']['reasoning_effort'],'none')

    @patch.dict('os.environ',{'AZURE_OPENAI_ENDPOINT':'','AZURE_OPENAI_API_KEY':'','AZURE_OPENAI_DEPLOYMENT':''})
    def test_missing_azure_credentials_fail_explicitly(self):
        with self.assertRaises(ProviderError):AzureModel().complete([],[])


if __name__=='__main__': unittest.main()
