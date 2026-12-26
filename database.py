import sqlite3
from pathlib import Path
from datetime import datetime

class Journal:
    def __init__(self, path=None):
        self.db = sqlite3.connect(path if path is not None else Path(__file__).with_name('events.sqlite3'))
        self.db.execute('CREATE TABLE IF NOT EXISTS events(dt, obj, mode, status, reason)')
    def save(self, rows):
        stamp = datetime.now().strftime('%d.%m.%Y %H:%M:%S')
        with self.db:
            self.db.executemany('INSERT INTO events VALUES(?,?,?,?,?)', [(stamp,*r) for r in rows])
    def recent(self):
        return self.db.execute('SELECT * FROM events ORDER BY rowid DESC LIMIT 5000').fetchall()
    def clear(self):
        with self.db:
            self.db.execute('DELETE FROM events')
