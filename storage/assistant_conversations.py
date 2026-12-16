"""Versioned chat archive; independent of trading and API credential stores."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import stat
from uuid import uuid4


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, path):
        self.path = Path(path)

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(mode=stat.S_IRUSR | stat.S_IWUSR, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys = ON')
        db.execute('CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, payload TEXT NOT NULL)')
        return db

    def list(self):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                'SELECT id,title,created_at,updated_at FROM conversations ORDER BY updated_at DESC LIMIT 50')]

    def get(self, identity):
        with closing(self.connect()) as db:
            row = db.execute('SELECT * FROM conversations WHERE id = ?', (identity,)).fetchone()
            if row is None:
                raise KeyError('المحادثة غير موجودة.')
            result = dict(row)
            result['schema_version'] = 1
            result['messages'] = [json.loads(item[0]) for item in db.execute(
                'SELECT payload FROM messages WHERE conversation_id = ? ORDER BY id', (identity,))]
            return result

    def append(self, identity, question, reply):
        moment = timestamp()
        with closing(self.connect()) as db, db:
            if identity is None:
                identity = str(uuid4())
                db.execute('INSERT INTO conversations VALUES (?, ?, ?, ?)',
                    (identity, question[:80], moment, moment))
            elif db.execute('SELECT id FROM conversations WHERE id = ?', (identity,)).fetchone() is None:
                raise KeyError('المحادثة غير موجودة.')
            # Only explicit chat data, never provider configuration or request headers.
            user = dict(role='user', text=question, at=moment)
            allowed = {'answer', 'sources', 'searched', 'search_requested', 'search_provider',
                       'search_html', 'truncated', 'search_notice', 'model', 'source_scope', 'search_query', 'retrieved_at', 'interface_snapshot'}
            model = {key: value for key, value in reply.items() if key in allowed}
            model.update(role='model', text=reply['answer'], at=moment)
            for item in (user, model):
                db.execute('INSERT INTO messages (conversation_id,payload) VALUES (?,?)',
                    (identity, json.dumps(item, ensure_ascii=False, allow_nan=False)))
            db.execute('UPDATE conversations SET updated_at = ? WHERE id = ?', (moment, identity))
        return identity

    def remove(self, identity):
        with closing(self.connect()) as db, db:
            db.execute('DELETE FROM conversations WHERE id = ?', (identity,))

    def export(self, identity, format):
        chat = self.get(identity)
        if format == 'json':
            content = json.dumps(chat, ensure_ascii=False, indent=2)
            extension = 'json'
        else:
            lines = ['# ' + chat['title'], '', 'Created (UTC): ' + chat['created_at'], '']
            for message in chat['messages']:
                lines += ['## ' + ('أنت' if message['role'] == 'user' else 'المساعد'), '', message['text'], '']
                if message.get('search_provider'):
                    lines += ['محرك البحث: ' + message['search_provider'], '']
                for source in message.get('sources', []):
                    lines += [f'[{source["number"]}] {source["title"]}: {source["url"]}']
                if message.get('interface_snapshot'):
                    lines += ['', '### لقطة الأرقام وقت السؤال', '', '```json',
                        json.dumps(message['interface_snapshot'], ensure_ascii=False, indent=2), '```']
                lines += ['']
            content, extension = '\n'.join(lines), 'md'
        return dict(filename=f'irtiqaa-chat-{identity}.{extension}', content=content)
