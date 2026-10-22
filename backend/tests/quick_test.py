import httpx, asyncio, sys, json
sys.path.insert(0, '/opt/sqlbot/app')
from common.utils.crypto import sqlbot_encrypt

BASE = 'http://localhost:8000/api/v1'

enc_user = asyncio.run(sqlbot_encrypt('admin'))
enc_pwd = asyncio.run(sqlbot_encrypt('SQLBot@123456'))
r = httpx.post(f'{BASE}/login/access-token', data={'username': enc_user, 'password': enc_pwd}, timeout=30)
print(f'Login: {r.status_code}')
body = r.json()
t = body.get('data', {}).get('access_token', '')
token_preview = t[:20] if t else 'EMPTY'
print(f'Token: {token_preview}')

if not t:
    print('Login failed!')
    sys.exit(1)

h = {'Authorization': f'Bearer {t}'}
r2 = httpx.post(f'{BASE}/chat/start', json={'datasource': 2, 'question': 'test'}, headers=h, timeout=30)
print(f'Chat status: {r2.status_code}')
print(f'Chat body: {r2.text[:300]}')
try:
    body2 = r2.json()
    chat_id = body2.get('id', body2.get('data', {}).get('id', 0)) if isinstance(body2, dict) else 0
    print(f'Chat ID: {chat_id}')
except:
    chat_id = 0
    print('Chat: not JSON')

if chat_id:
    r3 = httpx.post(f'{BASE}/chat/question', json={'chat_id': chat_id, 'question': '查询所有商品'}, headers=h, timeout=120)
    events = [l for l in r3.text.strip().split('\n') if l]
    print(f'Question: {r3.status_code}, events={len(events)}')
    for ev in events[:5]:
        print(f'  {ev[:120]}')