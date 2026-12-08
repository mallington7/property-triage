"""Users and login.

Users are configured outside the code and the image, then seeded into SQLite at startup with a
salted password hash (werkzeug scrypt). Sources, first match wins:

  APP_USERS_SECRET_ARN   Secrets Manager secret holding the user list
  APP_USERS_SSM_PARAM    SSM Parameter Store SecureString holding the user list
  APP_USERS              plain environment variable (local use / vm.env)

The user list is either JSON  {"alice": "pw", "bob": {"password": "pw", "role": "admin"}}
or lines/semicolons          alice=pw;bob=pw      (APP_ADMINS="bob" makes bob an admin).

Back-compat: the second project's single login (APP_USER + APP_PASSWORD[_SECRET_ARN|_SSM_PARAM])
still works and becomes an admin user.

If no user is configured at all the app runs open (local development and tests only): every
request acts as a built-in admin called "local", and a warning is logged.

Roles: 'user' sees their own submissions; 'admin' (a reviewer) sees every submission. Conversations
and memory are private to their owner for everyone, admins included.

Browsers log in with a form and get a signed, HttpOnly session cookie. Scripts (the evaluation
runner, curl) can send HTTP Basic credentials instead; both resolve to the same users table.
"""
import json
import logging
import os
import secrets
import threading
import time

from werkzeug.security import check_password_hash, generate_password_hash

import db

log = logging.getLogger("auth")

LOCAL_USER = "local"
MAX_FAILURES = 5            # failed logins per username (or per IP) ...
LOCKOUT_SECONDS = 300       # ... within this window lock further attempts for the rest of it

# A real hash of a random string, so unknown usernames cost the same time as wrong passwords.
_DUMMY_HASH = generate_password_hash(secrets.token_urlsafe(16))


def _read_source(session, plain_var, arn_var, ssm_var):
    arn = os.environ.get(arn_var)
    if arn:
        return session.client("secretsmanager").get_secret_value(SecretId=arn)["SecretString"]
    param = os.environ.get(ssm_var)
    if param:
        return session.client("ssm").get_parameter(Name=param, WithDecryption=True)["Parameter"]["Value"]
    return os.environ.get(plain_var) or None


def parse_users(text, admins=()):
    """Parse a user list (JSON or name=password lines) into {username: (password, role)}."""
    admins = {a.strip().lower() for a in admins if a.strip()}
    out = {}
    text = (text or "").strip()
    if not text:
        return out
    if text.startswith("{"):
        for name, value in json.loads(text).items():
            if isinstance(value, dict):
                password, role = value.get("password", ""), value.get("role", "user")
            else:
                password, role = str(value), "user"
            out[name.strip()] = (password, role)
    else:
        for entry in text.replace("\n", ";").split(";"):
            if not entry.strip():
                continue
            name, sep, password = entry.partition("=")
            if not sep:
                raise ValueError("APP_USERS entries must look like name=password")
            out[name.strip()] = (password, "user")
    for name, (password, role) in list(out.items()):
        if not name or not password:
            raise ValueError(f"User '{name}' needs a name and a password")
        if len(password) < 8:
            raise ValueError(f"Password for '{name}' is shorter than 8 characters")
        if name.lower() in admins:
            out[name] = (password, "admin")
        elif role not in db.ROLES:
            raise ValueError(f"Unknown role '{role}' for '{name}'")
    return out


def configured_users(session):
    users = parse_users(_read_source(session, "APP_USERS", "APP_USERS_SECRET_ARN", "APP_USERS_SSM_PARAM"),
                        os.environ.get("APP_ADMINS", "").split(","))
    legacy = _read_source(session, "APP_PASSWORD", "APP_PASSWORD_SECRET_ARN", "APP_PASSWORD_SSM_PARAM")
    if legacy:
        users.setdefault(os.environ.get("APP_USER", "triage"), (legacy, "admin"))
    return users


def seed_users(session):
    """Create/update configured users. Returns the open-mode user id, or None when logins are required."""
    users = configured_users(session)
    if not users:
        log.warning("No users configured (APP_USERS / APP_USERS_SECRET_ARN): the app is open to anyone who "
                    "can reach it and everyone acts as '%s'. Use this for local development only.", LOCAL_USER)
        local_id = db.upsert_user(LOCAL_USER, _DUMMY_HASH, "admin")   # no password can match a random hash
        db.claim_unowned_submissions(local_id)
        return local_id
    first_admin = None
    for name, (password, role) in users.items():
        existing = db.get_user_by_name(name)
        if existing and existing["role"] == role and check_password_hash(existing["password_hash"], password):
            uid = existing["id"]                                    # unchanged: keep the stored hash
        else:
            uid = db.upsert_user(name, generate_password_hash(password), role)
        if role == "admin" and first_admin is None:
            first_admin = uid
    moved = db.claim_unowned_submissions(first_admin or db.get_user_by_name(next(iter(users)))["id"])
    if moved:
        log.info("Assigned %d submission(s) created before user accounts existed", moved)
    log.info("Logins required: %d configured user(s)", len(users))
    return None


class Lockout:
    """In-memory failed-login counter (one gunicorn worker, so one process holds all state)."""

    def __init__(self):
        self._fails = {}
        self._lock = threading.Lock()

    def _recent(self, key, now):
        return [t for t in self._fails.get(key, []) if now - t < LOCKOUT_SECONDS]

    def locked(self, *keys):
        now = time.monotonic()
        with self._lock:
            return any(len(self._recent(k, now)) >= MAX_FAILURES for k in keys)

    def fail(self, *keys):
        now = time.monotonic()
        with self._lock:
            for k in keys:
                self._fails[k] = self._recent(k, now) + [now]

    def clear(self, *keys):
        with self._lock:
            for k in keys:
                self._fails.pop(k, None)


lockout = Lockout()


def authenticate(username, password, ip=None):
    """Return the user dict, or None. Raises PermissionError while the username or IP is locked out."""
    username = (username or "").strip()
    keys = [f"user:{username.lower()}"] + ([f"ip:{ip}"] if ip else [])
    if lockout.locked(*keys):
        raise PermissionError("Too many failed attempts. Try again in a few minutes.")
    user = db.get_user_by_name(username) if username and username != LOCAL_USER else None
    if not check_password_hash(user["password_hash"] if user else _DUMMY_HASH, password or "") or not user:
        lockout.fail(*keys)
        log.warning(json.dumps({"event": "login_failed", "username": username[:64], "ip": ip}))
        return None
    lockout.clear(f"user:{username.lower()}")
    db.touch_login(user["id"])
    return user


def secret_key(data_dir):
    """Session signing key: SECRET_KEY if set, else a random key kept on the data volume (survives restarts)."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(data_dir, "session_secret")
    try:
        with open(path, encoding="ascii") as fh:
            key = fh.read().strip()
            if len(key) >= 32:
                return key
    except FileNotFoundError:
        pass
    key = secrets.token_urlsafe(48)
    os.makedirs(data_dir, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(key)
    return key
