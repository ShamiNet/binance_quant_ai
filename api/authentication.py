"""Deny requests before any endpoint side effect when credentials are absent."""
import os
import secrets
from starlette.responses import JSONResponse
from api.web_sessions import PUBLIC_PATHS, WebSessions, session_allowed


class ApiAuthentication:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') == '/health' or scope.get('path') in PUBLIC_PATHS:
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        session = None
        if b'authorization' not in headers and b'cookie' in headers:
            session = WebSessions().session(headers[b'cookie'].decode('latin-1'))
        if session:
            if not session_allowed(session, scope['method'], headers):
                return await JSONResponse({'detail': 'طلب جلسة غير مسموح؛ حدّث الصفحة.'},
                                          status_code=403, headers={'Cache-Control': 'no-store'})(scope, receive, send)
            scope.setdefault('state', {})['web_owner'] = True
        expected = os.getenv('QUANT_API_TOKEN', '').strip()
        if len(expected) < 32 and not session:
            response = JSONResponse({'detail': 'Execution API is disabled until configured.'}, status_code=503)
        else:
            headers = dict(scope.get('headers', []))
            authorization = headers.get(b'authorization', b'')
            scheme, _, supplied = authorization.partition(b' ')
            valid = session is not None or (scheme.lower() == b'bearer' and secrets.compare_digest(
                supplied, expected.encode('utf-8')))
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
