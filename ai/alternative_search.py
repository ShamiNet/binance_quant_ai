"""Keyless public search. No proxies, captcha solving or fetching result pages."""
import asyncio
from datetime import datetime, timezone
import html
import ipaddress
import re
from urllib.parse import urlparse, urldefrag


class SearchUnavailable(Exception):
    pass


def normalize_results(rows):
    results, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = row.get('href') or ''
        try:
            parsed = urlparse(url)
            if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
                continue
            host = parsed.hostname.lower()
            if host == 'localhost' or host.endswith(('.localhost', '.local')):
                continue
            try:
                if not ipaddress.ip_address(host).is_global:
                    continue
            except ValueError:
                pass
            url = urldefrag(url)[0]
        except ValueError:
            continue
        excerpt = re.sub(r'<[^>]*>', '', html.unescape(str(row.get('body') or ''))).strip()[:1024]
        title = re.sub(r'<[^>]*>', '', html.unescape(str(row.get('title') or ''))).strip()[:256]
        if url in seen or not excerpt or not title:
            continue
        seen.add(url)
        results.append(dict(number=len(results) + 1, title=title, url=url, excerpt=excerpt))
        if len(results) == 5:
            break
    return results


def _search(query):
    from ddgs import DDGS
    # Yahoo was verified from the application server. Do not select DDGS auto:
    # that could silently switch back to Google or attempt blocked engines.
    try:
        return DDGS(timeout=10).text(query, backend='yahoo', region='us-en', max_results=6)
    except Exception as error:
        # Reformulate only an empty-result response, never a challenge or rate limit.
        if str(error).strip() != 'No results found.':
            raise
        stop_words = {'what', 'is', 'are', 'a', 'an', 'the', 'in', 'of', 'meaning', 'definition', 'explain'}
        compact = ' '.join(word for word in query.split() if word.lower() not in stop_words)
        if not compact or compact == query:
            raise
        return DDGS(timeout=5).text(compact, backend='yahoo', region='us-en', max_results=6)


async def search_web(message, history, context):
    query = message.strip()
    if len(query) < 50:
        previous = next((item['text'] for item in reversed(history) if item['role'] == 'user'), '')
        query += ' ' + str(context.get('element') or previous)[:160]
    query = ' '.join(query.split())[:350]
    try:
        rows = await asyncio.wait_for(asyncio.to_thread(_search, query), timeout=14)
        results = normalize_results(rows)
        if not results:
            raise SearchUnavailable('لم يُرجع Yahoo نتائج صالحة لهذا السؤال؛ حاول بصياغة أكثر تحديدًا.')
        return dict(provider='Yahoo', query=query, retrieved_at=datetime.now(timezone.utc).isoformat(), results=results)
    except SearchUnavailable:
        raise
    except Exception:
        raise SearchUnavailable('تعذر البحث البديل دون مفتاح حاليًا؛ قد تكون الخدمة متوقفة أو تقيّد الطلبات. لم تُختلق مصادر.') from None
