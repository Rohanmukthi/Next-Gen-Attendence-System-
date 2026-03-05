from cryptography.fernet import Fernet
import os

KEY_FILE = "secret.key"

def load_key():
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "rb") as f:
            return f.read()
    else:
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
        return key

key = load_key()
cipher = Fernet(key)

def encrypt_data(data_bytes):
    return cipher.encrypt(data_bytes)

def decrypt_data(encrypted_bytes):
    return cipher.decrypt(encrypted_bytes)
