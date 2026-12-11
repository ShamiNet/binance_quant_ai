"""Deny requests before any endpoint side effect when credentials are absent."""
import os
import secrets
from starlette.responses import JSONResponse


class ApiAuthentication:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') == '/health':
            return await self.app(scope, receive, send)
        expected = os.getenv('QUANT_API_TOKEN', '').strip()
        if len(expected) < 32:
            response = JSONResponse({'detail': 'Execution API is disabled until configured.'}, status_code=503)
        else:
            headers = dict(scope.get('headers', []))
            authorization = headers.get(b'authorization', b'')
            scheme, _, supplied = authorization.partition(b' ')
            valid = scheme.lower() == b'bearer' and secrets.compare_digest(
                supplied, expected.encode('utf-8'))
            if valid:
                async def private_send(message):
                    if message['type'] == 'http.response.start':
                        headers = [(key, value) for key, value in message.get('headers', [])
                                   if key.lower() != b'cache-control']
                        message = message | {'headers': headers + [(b'cache-control', b'no-store')]}
                    await send(message)
                return await self.app(scope, receive, private_send)
            response = JSONResponse({'detail': 'Authentication required.'}, status_code=401,
                                    headers={'WWW-Authenticate': 'Bearer', 'Cache-Control': 'no-store'})
        await response(scope, receive, send)
