import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse
from lyric_agent.providers import LrcLib, ProviderError

ROW={'id':1,'trackName':'Song','artistName':'Singer','duration':120,'syncedLyrics':'[00:01]Hello'}
class SearchTests(unittest.TestCase):
    @patch('lyric_agent.providers.time.sleep')
    @patch('lyric_agent.providers.request_json')
    def test_artist_mismatch_falls_back_to_keyword_then_title(self, request, sleep):
        request.side_effect=[[],[],[ROW]]
        results=LrcLib().search('Song (Official Video).mp3','Singer feat. Other')
        self.assertTrue(results[0]['has_lyrics'])
        queries=[parse_qs(urlparse(c.args[0]).query) for c in request.call_args_list]
        self.assertEqual(queries[1],{'q':['Song Singer feat. Other']})
        self.assertEqual(queries[2],{'track_name':['Song']})
        self.assertEqual(sleep.call_count,2)

    @patch('lyric_agent.providers.request_json', return_value=[ROW | {'id': 2, 'syncedLyrics': '[04:20.73] ', 'plainLyrics': None}, ROW])
    def test_empty_entries_are_not_reported_as_synced_lyrics(self, request):
        empty, real = LrcLib().search('Song', 'Singer')
        self.assertEqual((empty['has_lyrics'], empty['has_timestamps'], empty['line_count']), (False, False, 0))
        self.assertEqual((real['has_lyrics'], real['has_timestamps'], real['line_count']), (True, True, 1))

    @patch('lyric_agent.providers.request_json', return_value=[ROW])
    def test_structured_results_do_not_trigger_extra_requests(self, request):
        self.assertEqual(len(LrcLib().search('Song','Singer')),1)
        self.assertEqual(request.call_count,1)

    @patch('lyric_agent.providers.request_json', side_effect=ProviderError('Provider returned HTTP 429.'))
    def test_provider_failure_is_not_hidden_as_empty_results(self, request):
        with self.assertRaises(ProviderError):
            LrcLib().search('Song','Singer')
        self.assertEqual(request.call_count,1)
