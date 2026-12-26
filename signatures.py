"""Strict local/HTTPS import of SHA-256 text only. No fetching objects."""
import re
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from scanner import BASE
MAX_BYTES=8*1024*1024
MAX_HASHES=100000

def parse_bytes(data,allow_empty=False):
    if len(data)>MAX_BYTES:raise ValueError('Файл списка слишком велик.')
    try:lines=data.decode('utf-8-sig').splitlines()
    except UnicodeError:raise ValueError('Ожидается UTF-8.') from None
    out=set()
    for i,line in enumerate(lines,1):
        s=line.strip().lower()
        if not s or s.startswith('#'):continue
        if not re.fullmatch('[a-f0-9]{64}',s):
            raise ValueError(f'Некорректная строка {i}. Нужен один SHA-256 на строку.')
        out.add(s)
        if len(out)>MAX_HASHES:raise ValueError('Лимит 100000 записей.')
    if not out and not allow_empty:raise ValueError('Список пуст.')
    return out-BASE

def parse(path):
    with Path(path).open('rb') as f:return parse_bytes(f.read(MAX_BYTES+1))

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise ValueError('Перенаправления источника отключены.')

def fetch_hashes(url):
    """Only operator-approved HTTPS text, no credentials, no redirects and no local file transmission."""
    p=urlsplit(url)
    if p.scheme!='https' or not p.hostname or p.username or p.password or p.fragment:
        raise ValueError('Укажите HTTPS-адрес утверждённого источника без учётных данных.')
    request=Request(url,headers={'Accept':'text/plain','User-Agent':'CyberGuard/1.0'})
    with build_opener(NoRedirect()).open(request,timeout=10) as f:
        # Some text feeds use application/octet-stream; strict parsing is decisive.
        data=f.read(MAX_BYTES+1)
    values=parse_bytes(data)
    if not values:raise ValueError('Источник не содержит новых допустимых хешей.')
    return values

class Signatures:
    def __init__(self,db):
        self.db=db
        db.execute('CREATE TABLE IF NOT EXISTS hashes (digest TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS hash_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
    def values(self):
        return frozenset(r[0] for r in self.db.execute('SELECT digest FROM hashes'))
    def info(self):
        return dict(self.db.execute('SELECT name,value FROM hash_meta'))
    def replace(self,values,source='Локальный импорт'):
        values=set(values)-BASE
        if len(values)>MAX_HASHES or any(not re.fullmatch('[a-f0-9]{64}',v) for v in values):
            raise ValueError('Некорректный список.')
        with self.db:
            self.db.execute('DELETE FROM hashes')
            self.db.executemany('INSERT INTO hashes VALUES (?)',[(v,) for v in values])
            self.db.executemany('INSERT OR REPLACE INTO hash_meta VALUES (?,?)',[
                ('updated',datetime.now().astimezone().isoformat(timespec='seconds')),
                ('source',source if values else 'Список пуст')])
    def update(self,url,fetcher=fetch_hashes):
        values=fetcher(url)
        self.replace(values,'Утверждённый HTTPS-источник')
