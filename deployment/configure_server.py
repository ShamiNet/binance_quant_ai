import os
import re
import secrets
from pathlib import Path
from dotenv import dotenv_values


def configure_server(backups):
    env = Path('/opt/binance_quant_ai/.env')
    backups.remember(env)
    current = dotenv_values(env)
    content = env.read_text(encoding='utf-8') if env.exists() else ''
    for key in ('QUANT_API_TOKEN', 'STRATEGY_ADMIN_TOKEN'):
        value = (current.get(key) or '').strip()
        if len(value) < 32:
            value = secrets.token_urlsafe(36)
        content = re.sub(rf'(?m)^\s*(?:export\s+)?{key}\s*=.*\n?', '', content)
        content = content.rstrip() + '\n' + key + '=' + value + '\n'
    env.write_text(content, encoding='utf-8')
    os.chmod(env, 6 << 6)

    unit = Path('/etc/systemd/system/binance-quant.service.d/quant-security.conf')
    backups.remember(unit)
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text('[Service]\nExecStart=\n'
                    'ExecStart=/opt/binance_quant_ai/.venv/bin/uvicorn api.server:app '
                    '--host 127.0.0.1 --port 8555\n', encoding='utf-8')

    snippet = Path('/etc/nginx/snippets/binance-quant.conf')
    backups.remember(snippet)
    snippet.write_text('''location ^~ /quant/ {
    if ($scheme != https) { return 403; }
    proxy_pass http://127.0.0.1:8555/;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_read_timeout 185s;
    client_max_body_size 1m;
    limit_req zone=api_limit burst=25 nodelay;
}
''', encoding='utf-8')
    site = Path('/etc/nginx/conf.d/shami-5sim.conf')
    backups.remember(site)
    text = site.read_text(encoding='utf-8')
    marker = 'include /etc/nginx/snippets/binance-quant.conf;'
    if marker not in text:
        server = text.rindex('server_name irtiqaa.freemyip.com;')
        match = re.search(r'(?m)^\s*location\s+/\s*\{', text[server:])
        if match is None:
            raise RuntimeError('HTTPS server location anchor was not found.')
        location = server + match.start()
        text = text[:location] + '    ' + marker + '\n\n' + text[location:]
        site.write_text(text, encoding='utf-8')
