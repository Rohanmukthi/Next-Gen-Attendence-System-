import sqlite3
from datetime import datetime

DB_NAME = "database.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        name TEXT,
        encoding BLOB
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        name TEXT,
        date TEXT,
        time TEXT
    )
    """)

    conn.commit()
    conn.close()


def add_user(name, encoding):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO users VALUES (?, ?)", (name, encoding))
    conn.commit()
    conn.close()


def get_users():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT name, encoding FROM users")
    data = c.fetchall()
    conn.close()
    return data


def mark_attendance(name):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    c.execute("INSERT INTO attendance VALUES (?, ?, ?)", (name, date, time))
    conn.commit()
    conn.close()
