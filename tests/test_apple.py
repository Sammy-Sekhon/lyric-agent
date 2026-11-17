import base64
import copy
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from lyric_agent.apple_music import AppleMusic, MatchedLyrics, match_record, normalize_track, b64url, der_to_jose
from lyric_agent.core import Store, DEMO_RECORD, DEMO_TRANSLATIONS
from lyric_agent.providers import ProviderError

TRACK={'id':'12345','provider':'apple_music','storefront':'us','title':'Across the Window',
       'artist':'Original project sample','album':'Prototype fixtures','duration':24.0}


class AppleTests(unittest.TestCase):
    def test_normalize_apple_milliseconds(self):
        track=normalize_track({'id':'12','attributes':{'name':'Song','artistName':'Artist','durationInMillis':123456}},'us')
        self.assertEqual(track['duration'],123.456)
        self.assertEqual(track['provider'],'apple_music')

    def test_matching_rejects_wrong_version_artist_and_duration(self):
        self.assertTrue(match_record(TRACK,DEMO_RECORD)['compatible'])
        for change in [{'trackName':'Across the Window (Live)'},{'artistName':'Another Artist'},{'duration':27},{'duration':float('nan')},{'instrumental':True}]:
            self.assertFalse(match_record(TRACK,dict(DEMO_RECORD,**change))['compatible'])
        self.assertTrue(match_record(TRACK,dict(DEMO_RECORD,duration=26))['compatible'])

    def test_fetched_record_revalidated_server_side(self):
        class Source:
            def fetch(self,_):return dict(DEMO_RECORD,trackName='Wrong song')
        with self.assertRaisesRegex(ValueError,'do not match'):MatchedLyrics(Source(),TRACK).fetch(1)

    def test_music_link_persisted_without_changing_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp)/'test.db')
            original=store.save(DEMO_RECORD,'Spanish','model',DEMO_TRANSLATIONS)
            linked=store.save(dict(DEMO_RECORD,music=TRACK),'Spanish','model',DEMO_TRANSLATIONS)
            self.assertNotEqual(original['id'],linked['id'])
            self.assertEqual(store.get(linked['id'])['music'],TRACK)
            self.assertIsNone(store.get(original['id'])['music'])

    @patch.dict(os.environ,{'APPLE_MUSIC_DEVELOPER_TOKEN':'','APPLE_MUSIC_TEAM_ID':'','APPLE_MUSIC_KEY_ID':'','APPLE_MUSIC_PRIVATE_KEY_PATH':''})
    def test_missing_apple_configuration_is_explicit(self):
        apple=AppleMusic();self.assertFalse(apple.configured)
        with self.assertRaises(ProviderError):apple.token()

    def test_expired_token_rejected_without_leaking_it(self):
        token='.'.join([b64url(json.dumps({'alg':'ES256'}).encode()),b64url(json.dumps({'exp':1}).encode()),'fake'])
        with patch.dict(os.environ,{'APPLE_MUSIC_DEVELOPER_TOKEN':token}):
            with self.assertRaises(ProviderError) as err:AppleMusic().token()
            self.assertNotIn(token,str(err.exception))

    @patch('lyric_agent.apple_music.request_json')
    def test_catalog_url_and_storefront_validated(self, request):
        apple=AppleMusic()
        request.return_value={'results':{'songs':{'data':[]}}}
        with patch.object(apple,'token',return_value='test-token'):
            self.assertEqual(apple.search('title & artist','ca','http://localhost:8765'),[])
            self.assertIn('catalog/ca/search?term=title+%26+artist',request.call_args.args[0])
            with self.assertRaises(ValueError):apple.track('../../secret','us','http://localhost:8765')
            with self.assertRaises(ValueError):apple.search('x','us/../../','http://localhost:8765')

    def test_generated_token_signature_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            key=Path(directory)/'test.p8';public=Path(directory)/'public.pem'
            subprocess.run(['openssl','genpkey','-algorithm','EC','-pkeyopt','ec_paramgen_curve:P-256','-out',str(key)],check=True,capture_output=True)
            subprocess.run(['openssl','pkey','-in',str(key),'-pubout','-out',str(public)],check=True,capture_output=True)
            with patch.dict(os.environ,{'APPLE_MUSIC_DEVELOPER_TOKEN':'','APPLE_MUSIC_TEAM_ID':'ABCDEFGHIJ','APPLE_MUSIC_KEY_ID':'1234567890','APPLE_MUSIC_PRIVATE_KEY_PATH':str(key),'PORT':'8765'}):
                apple=AppleMusic();token=apple.token();self.assertEqual(token,apple.token())
            header,payload,sig=token.split('.')
            decode=lambda value:base64.urlsafe_b64decode(value+'='*(-len(value)%4))
            claims=json.loads(decode(payload));self.assertGreater(claims['exp'],time.time())
            self.assertIn('http://127.0.0.1:8765',claims['origin'])
            raw=decode(sig);self.assertEqual(len(raw),64)
            parts=[]
            for piece in (raw[:32],raw[32:]):
                piece=piece.lstrip(b'\0') or b'\0'
                if piece[0]&128:piece=b'\0'+piece
                parts.append(b'\x02'+bytes([len(piece)])+piece)
            sequence=b''.join(parts);der=b'\x30'+bytes([len(sequence)])+sequence
            self.assertEqual(der_to_jose(der),raw)
            signature=Path(directory)/'signature.der';signature.write_bytes(der)
            result=subprocess.run(['openssl','dgst','-sha256','-verify',str(public),'-signature',str(signature)],input=(header+'.'+payload).encode(),capture_output=True)
            self.assertEqual(result.returncode,0)

if __name__=='__main__':unittest.main()
