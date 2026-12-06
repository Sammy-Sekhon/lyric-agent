import os
import stat
import tempfile
import unittest
from pathlib import Path
from lyric_agent import settings


class SettingsTests(unittest.TestCase):
    def test_endpoint_is_reduced_to_the_resource_address(self):
        self.assertEqual(settings.endpoint('https://my-res.openai.azure.com/openai/v1/chat/completions?x=1'),
                         'https://my-res.openai.azure.com')
        self.assertEqual(settings.endpoint('my-res.services.ai.azure.com'), 'https://my-res.services.ai.azure.com')
        for bad in ('http://my-res.openai.azure.com', 'https://example.com', 'https://evil.com/.openai.azure.com',
                    'https://user:pw@my-res.openai.azure.com'):
            with self.assertRaises(ValueError):
                settings.endpoint(bad)

    def test_clean_skips_blanks_and_rejects_bad_values(self):
        key = 'a' * 32
        self.assertEqual(settings.clean({'AZURE_OPENAI_API_KEY': '  ' + key + ' ', 'YOUTUBE_API_KEY': '',
                                         'AZURE_OPENAI_DEPLOYMENT': None}), {'AZURE_OPENAI_API_KEY': key})
        for values in ({'PORT': '1'}, {'YOUTUBE_API_KEY': 'has space in it 123456'}, {'YOUTUBE_API_KEY': 'k\nX=1' + 'a' * 20},
                       {'AZURE_OPENAI_DEPLOYMENT': 'https://x'}, {'AZURE_OPENAI_API_KEY': 5}, []):
            with self.assertRaises(ValueError):
                settings.clean(values)

    def test_summary_never_contains_secrets(self):
        env = {'AZURE_OPENAI_ENDPOINT': 'https://r.openai.azure.com', 'AZURE_OPENAI_API_KEY': 'secret-value-123456'}
        out = settings.summary(env)
        self.assertNotIn('secret-value-123456', repr(out))
        self.assertTrue(out['AZURE_OPENAI_API_KEY']['set'])
        self.assertEqual(out['AZURE_OPENAI_ENDPOINT']['value'], 'https://r.openai.azure.com')
        self.assertFalse(out['YOUTUBE_API_KEY']['set'])

    def test_write_env_keeps_other_lines_and_is_private(self):
        folder = Path(tempfile.mkdtemp())
        env = folder / '.env'
        env.write_text('# comment\nAZURE_OPENAI_API_KEY=old\nPORT=8765\n')
        settings.write_env(env, {'AZURE_OPENAI_API_KEY': 'new', 'YOUTUBE_API_KEY': 'yt'})
        self.assertEqual(env.read_text(), '# comment\nAZURE_OPENAI_API_KEY=new\nPORT=8765\n\nYOUTUBE_API_KEY=yt\n')
        self.assertEqual(stat.S_IMODE(os.stat(env).st_mode), 0o600)
        # A missing .env starts from .env.example.
        example, fresh = folder / '.env.example', folder / 'fresh.env'
        example.write_text('# help\nYOUTUBE_API_KEY=\n')
        settings.write_env(fresh, {'YOUTUBE_API_KEY': 'k'}, example)
        self.assertEqual(fresh.read_text(), '# help\nYOUTUBE_API_KEY=k\n')
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ['.env', '.env.example', 'fresh.env'])


if __name__ == '__main__':
    unittest.main()
