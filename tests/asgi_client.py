"""In-process ASGI requests without network access or live application startup."""
import json


async def request(app, method, path, body=None, token=None, query='', api_token=None):
    payload = json.dumps(body).encode() if body is not None else b''
    headers = [(b'content-type', b'application/json')]
    if token:
        headers.append((b'x-strategy-token', token.encode()))
    if api_token:
        headers.append((b'authorization', ('Bearer ' + api_token).encode()))
    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1',
                 method=method, scheme='https', path=path, raw_path=path.encode(),
                 query_string=query.encode(), headers=headers,
                 server=('testserver', 443), client=('127.0.0.1', 12345), root_path='')
    messages = []

    async def receive():
        return {'type': 'http.request', 'body': payload, 'more_body': False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = next(m['status'] for m in messages if m['type'] == 'http.response.start')
    content = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    return status, json.loads(content)
