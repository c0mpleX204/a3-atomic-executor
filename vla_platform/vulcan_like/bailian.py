"""Small, bounded Bailian Chat Completions client. No credentials in records."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request


class APIError(RuntimeError):
    pass


class APIBudgetExhausted(APIError):
    """A local episode limit was reached before sending the next request."""


def _local_encrypted_key(provider='Bailian'):
    """Read only our dedicated, user-created Windows DPAPI credential file."""
    if os.name != 'nt':
        return ''
    path = Path.home() / '.codex' / 'secrets' / f'vulcan-{provider.lower()}-key.dpapi'
    if not path.is_file():
        return ''
    environment = dict(os.environ, VULCAN_KEY_PATH=str(path))
    command = ("$ErrorActionPreference='Stop'; "
               "$s=ConvertTo-SecureString ([IO.File]::ReadAllText($env:VULCAN_KEY_PATH).Trim()); "
               "try {[Console]::Write([System.Net.NetworkCredential]::new('', $s).Password)} "
               "finally {$s.Dispose()}")
    try:
        shell = shutil.which('pwsh') or shutil.which('powershell')
        if shell is None:
            raise OSError('PowerShell unavailable')
        result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', command],
            env=environment, capture_output=True, text=True, timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError(f'Could not load the dedicated encrypted {provider} key') from None
    if result.returncode or not result.stdout.strip():
        raise ValueError(f'Could not decrypt the dedicated {provider} key for this Windows user')
    return result.stdout.strip()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward Authorization to a redirected host.


@dataclass
class BailianClient:
    api_key: str = field(repr=False)
    base_url: str = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    model: str = 'qwen3.8-flash'
    max_calls: int = 10
    timeout_s: float = 45
    max_reported_tokens: int | None = None
    max_output_tokens: int = 1400
    json_mode: bool = True
    provider_name: str = 'Bailian'
    calls: int = field(default=0, init=False)
    records: list = field(default_factory=list, init=False)

    def __post_init__(self):
        url = urllib.parse.urlsplit(self.base_url)
        if (url.scheme != 'https' or not url.hostname or url.username or
                url.password or url.query or url.fragment or '{' in self.base_url):
            raise ValueError('BAILIAN_BASE_URL must be an HTTPS API base URL without placeholders')
        self.base_url = self.base_url.rstrip('/')
        if not self.api_key.strip():
            raise ValueError('Set DASHSCOPE_API_KEY in this process; do not put it in source files')
        if not 1 <= self.max_calls <= 30 or not 0 < self.timeout_s <= 60 or not 1 <= self.max_output_tokens <= 4096:
            raise ValueError('Invalid request budget or timeout')

    @classmethod
    def from_env(cls, **limits):
        return cls(api_key=os.environ.get('DASHSCOPE_API_KEY', '') or _local_encrypted_key(),
                   base_url=os.environ.get('BAILIAN_BASE_URL', cls.base_url),
                   model=os.environ.get('BAILIAN_MODEL', cls.model), **limits)

    @classmethod
    def from_siliconflow_keyfile(cls, **limits):
        key = _local_encrypted_key('SiliconFlow')
        if not key:
            raise ValueError('Enter your SiliconFlow API key in the local secure prompt first')
        return cls(api_key=key, base_url='https://api.siliconflow.cn/v1', model='Qwen/Qwen3.8-27B',
                   provider_name='SiliconFlow', **limits)


    def complete(self, messages, *, role, tools=None, tool_choice=None):
        if self.calls >= self.max_calls:
            raise APIBudgetExhausted('API request budget exhausted; no automatic retry')
        used=sum(record.get('usage',{}).get('total_tokens',0) for record in self.records)
        if self.max_reported_tokens is not None and used>=self.max_reported_tokens:
            raise APIBudgetExhausted('Reported API token limit reached; no further request issued')
        body = dict(model=self.model, messages=messages, max_tokens=self.max_output_tokens,
                    stream=False, enable_thinking=False)
        if tools:
            body.update(tools=tools, tool_choice=tool_choice or 'auto', parallel_tool_calls=False)
        elif self.json_mode:
            body['response_format'] = {'type': 'json_object'}
        request = urllib.request.Request(self.base_url + '/chat/completions',
            data=json.dumps(body, allow_nan=False).encode('utf-8'),
            headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'},
            method='POST')
        self.calls += 1
        started = time.perf_counter()
        record = {'role': role, 'call': self.calls}
        self.records.append(record)
        try:
            with urllib.request.build_opener(_NoRedirect()).open(request, timeout=self.timeout_s) as response:
                response_body = response.read(2_000_000)
        except urllib.error.HTTPError as exc:
            record['http_status'] = exc.code
            code,detail='',''
            try:
                error=json.loads(exc.read(20000)).get('error',{})
                code=str(error.get('code','')).replace(self.api_key,'[redacted]')[:100]
                detail=str(error.get('message','')).replace(self.api_key,'[redacted]')[:300]
            except (ValueError,TypeError,AttributeError):
                pass
            record['error_code']=code
            # Only sanitized error fields, never raw headers/request/error body.
            raise APIError(f'{self.provider_name} HTTP {exc.code} {code}: '
                           f'{detail or "check model access, quota and region"}') from None
        except (OSError, HTTPException) as exc:
            cause = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException) else exc
            record['error_type'] = type(cause).__name__
            raise APIError(f'{self.provider_name} transport failure ({record["error_type"]}); no automatic retry') from None
        finally:
            record['wall_seconds'] = round(time.perf_counter() - started, 3)
        try:
            result = json.loads(response_body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            record['error_type'] = type(exc).__name__
            raise APIError(f'{self.provider_name} response was not valid JSON; no automatic retry') from None
        if not isinstance(result, dict):
            raise APIError('Unexpected Chat Completions response')
        usage = result.get('usage', {})
        record['usage'] = {k: v for k, v in usage.items()
                           if k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                           and isinstance(v, int) and not isinstance(v, bool) and v >= 0} if isinstance(usage, dict) else {}
        try:
            choice = result['choices'][0]
            if choice.get('finish_reason') not in ('stop', 'tool_calls'):
                raise APIError('Incomplete model output; refusing to execute')
            return choice['message']
        except (KeyError, IndexError, TypeError):
            raise APIError('Unexpected Chat Completions response') from None


def json_content(message):
    try:
        value = json.loads(message['content'], parse_constant=lambda _: None)
    except (TypeError, KeyError, ValueError):
        raise APIError('Model must return one valid JSON object') from None
    if not isinstance(value, dict):
        raise APIError('Model output must be a JSON object')
    return value


def image_part(rgb):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded}}
