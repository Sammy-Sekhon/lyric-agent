"""Keys and endpoints entered in the app's Settings dialog (standard library only).

People who have never edited a `.env` file can paste their Azure and YouTube details into the
browser instead. The server validates them, writes them into the same `.env` file a technical
user would edit (comments and other settings are kept; the file is readable only by its owner),
and applies them to the running server, so no restart is needed.

Secrets never travel back to the browser: the app only learns whether each key is saved. The
endpoint and deployment name are not secret and are shown so they can be corrected.
"""
import os
import re
import tempfile
import urllib.parse
from pathlib import Path

FIELDS = {
    'AZURE_OPENAI_ENDPOINT': {'secret': False},
    'AZURE_OPENAI_DEPLOYMENT': {'secret': False},
    'AZURE_OPENAI_API_KEY': {'secret': True},
    'YOUTUBE_API_KEY': {'secret': True},
}
AZURE_HOSTS = ('.openai.azure.com', '.services.ai.azure.com', '.cognitiveservices.azure.com')
KEY = re.compile(r'[A-Za-z0-9._~+/=-]{16,256}')
DEPLOYMENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')


def clean(values):
    """Validated {NAME: value} for the fields that were filled in; blank means "keep as is".

    Raises ValueError naming the field, in words a non-technical user can act on.
    """
    if not isinstance(values, dict) or set(values) - set(FIELDS):
        raise ValueError('Unknown setting.')
    out = {}
    for name, value in values.items():
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError('Settings must be text.')
        value = value.strip()
        if not value:
            continue
        if name == 'AZURE_OPENAI_ENDPOINT':
            out[name] = endpoint(value)
        elif name == 'AZURE_OPENAI_DEPLOYMENT':
            if not DEPLOYMENT.fullmatch(value):
                raise ValueError('The deployment name is the name you gave the model in Azure AI Foundry '
                                 '(letters, digits, dots, dashes or underscores), not a URL or a key.')
            out[name] = value
        elif not KEY.fullmatch(value):
            label = 'Azure API key' if name == 'AZURE_OPENAI_API_KEY' else 'YouTube API key'
            raise ValueError(f'That does not look like a {label}: paste the key itself, without spaces or quotes.')
        else:
            out[name] = value
    return out


def endpoint(value):
    """The resource endpoint (scheme + host). Accepts a pasted URL with a path, e.g. the
    `…/openai/v1/chat/completions` address Azure shows, and keeps only what the app needs."""
    if '://' not in value:
        value = 'https://' + value
    parsed = urllib.parse.urlparse(value)
    host = (parsed.hostname or '').lower()
    if parsed.scheme != 'https' or not host.endswith(AZURE_HOSTS) or parsed.username or parsed.password:
        raise ValueError('The Azure endpoint looks like https://YOUR-RESOURCE.openai.azure.com (find it under '
                         '"Keys and Endpoint" in the Azure portal or on the deployment page in Azure AI Foundry).')
    return f'https://{host}' + (f':{parsed.port}' if parsed.port else '')


def summary(environ=os.environ):
    """What the browser may know: which settings are saved, and the non-secret values."""
    return {name: {'set': bool(environ.get(name)), 'secret': spec['secret'],
                   **({} if spec['secret'] else {'value': environ.get(name, '')})}
            for name, spec in FIELDS.items()}


def write_env(path, updates, example=None):
    """Set `updates` in the .env file at `path`, keeping every other line. A missing file
    starts from `example` (.env.example) when there is one. Written atomically, mode 0600."""
    path = Path(path)
    if path.exists():
        lines = path.read_text(encoding='utf-8').splitlines()
    elif example and Path(example).exists():
        lines = Path(example).read_text(encoding='utf-8').splitlines()
    else:
        lines = []
    pending = dict(updates)
    for i, line in enumerate(lines):
        match = re.match(r'\s*(?:export\s+)?([A-Z0-9_]+)\s*=', line)
        if match and match[1] in pending:
            lines[i] = f'{match[1]}={pending.pop(match[1])}'  # validated: no spaces, quotes, # or newlines
    if pending:
        if lines and lines[-1].strip():
            lines.append('')
        lines += [f'{name}={value}' for name, value in pending.items()]
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.env.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
