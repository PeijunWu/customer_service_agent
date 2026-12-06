"""Out-of-band identity verification. Credentials are checked here and never reach the model.

Two ways in: the on-screen form, and in a voice call the customer may say the email and code. Spoken
credentials are parsed by this module from the transcript; that transcript is never passed to the model,
stored in the conversation, or written to traces.
"""
from __future__ import annotations

import hmac
import re
import secrets
import time
from collections import deque
from difflib import SequenceMatcher

from sqlalchemy import select

from .db import ActiveSession, Customer, hash_code, now
from .runtime import rt

MAX_ATTEMPTS = 4                              # per conversation
ACCOUNT_MAX_FAILS, ACCOUNT_WINDOW_S = 5, 900  # per account, across conversations: slows guessing a code
CODE_TTL_S = 600                              # a code is valid for ten minutes, once
SEND_LIMIT, SEND_WINDOW_S = 5, 900            # codes per address per window
CODE_SENT = "If that address matches an account, a verification code has been sent to it."
_DUMMY = hash_code("no-such-account")
_fails: dict[str, deque] = {}
_sends: dict[str, deque] = {}
_codes: dict[tuple[str, str], tuple[str, float]] = {}     # (conversation, address) -> (hash, expiry)


def reset() -> None:
    for store in (_fails, _sends, _codes):
        store.clear()


async def send_code(session_id: str, email: str) -> str | None:
    """Issue a one-time code for this conversation and address.

    This build has no mail system, so delivery is simulated: the code is returned to the caller, which shows it
    to the person in place of their inbox. Returns None when nothing is sent (no such account, too many codes,
    identity already settled). What the customer is told is the same sentence in every case (CODE_SENT).
    """
    email = (email or "").strip().lower()
    sess = await rt.sessions.get(session_id)
    if sess["identity"]["status"] in ("verified", "locked"):
        return None
    async with rt.maker() as db:
        known = (await db.execute(select(Customer.id).where(Customer.email == email))).scalar_one_or_none()
    times, now = _sends.setdefault(email, deque()), time.monotonic()
    while times and now - times[0] > SEND_WINDOW_S:
        times.popleft()
    if known is None or len(times) >= SEND_LIMIT:
        return None
    times.append(now)
    for key in [k for k, (_, expiry) in _codes.items() if expiry < now]:       # forget codes that have expired
        del _codes[key]
    code = f"{secrets.randbelow(10**6):06d}"
    _codes[(session_id, email)] = (hash_code(code), now + CODE_TTL_S)
    return code


def _account_blocked(email: str) -> bool:
    times, now = _fails.setdefault(email, deque()), time.monotonic()
    while times and now - times[0] > ACCOUNT_WINDOW_S:
        times.popleft()
    return len(times) >= ACCOUNT_MAX_FAILS


def sign_out(sess: dict) -> None:
    """Another conversation took over this customer's account: this one goes back to unverified and keeps
    nothing about the account. `superseded` makes the next turn say so."""
    sess["identity"].update(status="unverified", customer_id=None, email=None)
    sess.update(subscription=None, contract=None, superseded=True)


async def _take_over(customer_id: str, session_id: str) -> None:
    """Make this conversation the customer's only verified one. The previous one is signed out first, after any
    turn it is in the middle of has finished, so two conversations can never act on one account at once."""
    async with rt.maker() as db:
        row = await db.get(ActiveSession, customer_id)
    previous = row.session_id if row else None
    if previous and previous != session_id:
        async with rt.lock(previous):                  # waits for a turn in progress there
            old = await rt.sessions.get(previous)
            if old and old["identity"]["customer_id"] == customer_id and old["identity"]["status"] == "verified":
                sign_out(old)
                await rt.sessions.save(previous, old)
            rt.approvals.difference_update({a for a in rt.approvals if a[0] == previous})
    async with rt.maker() as db:
        row = await db.get(ActiveSession, customer_id)
        if row is None:
            db.add(ActiveSession(customer_id=customer_id, session_id=session_id))
        else:
            row.session_id, row.since = session_id, now()
        await db.commit()


async def still_active(session_id: str, customer_id: str) -> bool:
    """Checked at the start of every turn of a verified conversation. A conversation verified before this rule
    existed has no record yet: the first one to take a turn becomes the customer's live conversation."""
    async with rt.lock("customer:" + customer_id):
        async with rt.maker() as db:
            row = await db.get(ActiveSession, customer_id)
            if row is None:
                db.add(ActiveSession(customer_id=customer_id, session_id=session_id))
                await db.commit()
                return True
            return row.session_id == session_id


async def verify_credentials(session_id: str, email: str, code: str) -> str:
    """Returns the new identity status: verified | unverified | locked. Failure responses are uniform."""
    sess = await rt.sessions.get(session_id)
    ident = sess["identity"]
    if ident["status"] in ("verified", "locked"):
        return ident["status"]
    email = (email or "").strip().lower()
    async with rt.maker() as db:
        cust = (await db.execute(select(Customer).where(Customer.email == email))).scalar_one_or_none()
    issued = _codes.get((session_id, email))
    live = issued is not None and time.monotonic() < issued[1]
    expected = issued[0] if live else _DUMMY
    ok = hmac.compare_digest(expected, hash_code((code or "").strip())) and live and cust is not None and not _account_blocked(email)
    if ok:
        _fails.pop(email, None)
        _codes.pop((session_id, email), None)          # single use
        from . import history

        async with rt.lock("customer:" + cust.id):      # one take-over at a time per customer
            await _take_over(cust.id, session_id)
            ident.update(status="verified", customer_id=cust.id, email=cust.email)
            sess.pop("superseded", None)
            await rt.sessions.save(session_id, sess)
        await history.link(session_id, cust.id)        # this conversation now belongs to the customer's history
        return ident["status"]
    else:
        ident["attempts"] += 1
        if cust is not None:
            _fails.setdefault(email, deque()).append(time.monotonic())
        if ident["attempts"] >= MAX_ATTEMPTS:
            ident["status"] = "locked"
    await rt.sessions.save(session_id, sess)
    return ident["status"]


_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_EMAIL = re.compile(r"[a-z0-9._+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+")


# How a recogniser may write a digit when it does not format numbers. Used only while a code is being dictated.
_SOUNDS_LIKE = {**_DIGIT_WORDS, "o": "0", "won": "1", "to": "2", "too": "2", "tree": "3", "for": "4", "fore": "4",
                "ate": "8", "niner": "9"}


def spoken_digits(text: str, lenient: bool = False) -> str:
    """The digits in an utterance, in order: numerals ("482 913") or words ("four eight two"). With `lenient`, words
    that only sound like digits ("for", "to", "ate") count too."""
    words = _SOUNDS_LIKE if lenient else _DIGIT_WORDS
    return "".join(words.get(tok, tok if tok.isdigit() else "") for tok in re.findall(r"\d|[a-z]+", text.lower()))


def spoken_code(text: str) -> str | None:
    """Six digits said one at a time ("four eight two nine one three") or recognised as numerals ("482 913")."""
    digits = spoken_digits(text)
    return digits if len(digits) == 6 else None


_SYMBOLS = {"at": "@", "dot": ".", "period": ".", "point": ".", "underscore": "_", "dash": "-", "hyphen": "-", "minus": "-", "plus": "+"}
_TRAILING = {"please", "thanks", "thank", "you", "okay", "ok", "yes", "yeah", "there", "that's", "it", "that", "is"}


def spoken_email(text: str) -> str | None:
    """An address as it is said aloud, without a language model: "ava at northwind dot test", letters spelled out
    ("a v a at ..."), a domain the recogniser split ("north wind dot test"), and lead-in words ("my email is ...").

    The name before the @ is the last word before it, or the run of single letters before it if it was spelled."""
    t = text.lower().strip()
    m = _EMAIL.search(t)
    if m and " " not in t[max(0, m.start() - 2):m.start()].strip():      # already written as an address
        direct = m.group(0).strip(".")
    else:
        direct = None
    words = [_SYMBOLS.get(w, w) for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[@._+-]", t.replace("@", " @ "))]   # "it's" stays one word
    if "@" not in words:
        return direct
    at = len(words) - 1 - words[::-1].index("@")
    local: list[str] = []
    k = at - 1
    while k >= 0 and (len(words[k]) == 1 or (not local and words[k] not in _SYMBOLS.values())):
        spelled = len(words[k]) == 1
        local.insert(0, words[k])
        k -= 1
        if not spelled:                     # a whole word: keep going only through joiners (ava dot smith)
            while k >= 1 and words[k] in "._-+" and words[k - 1] not in _SYMBOLS.values():
                local[0:0] = [words[k - 1], words[k]]
                k -= 2
            break
    domain = words[at + 1:]
    while domain and (domain[-1] in _TRAILING or domain[-1] in "._-+"):
        domain.pop()
    candidate = "".join(local) + "@" + "".join(domain)
    return candidate if local and _EMAIL.fullmatch(candidate) else direct


def spell_email(email: str) -> str:
    """Letter by letter, for a caller who asks for the address to be spelled back."""
    names = {"@": "at", ".": "dot", "_": "underscore", "-": "dash", "+": "plus"}
    return ", ".join(names.get(ch, ch) for ch in email)


def say_email(email: str) -> str:
    """How an address is read back aloud. Only ever the address the caller said, never one from our records."""
    return email.replace("@", " at ").replace(".", " dot ").replace("_", " underscore ").replace("-", " dash ")


def _fragment(words: str) -> str:
    """A spoken piece of an address: "north wind", "w i n d", "dot test" -> northwind, wind, test"""
    return re.sub(r"[^a-z0-9._+-]", "", re.sub(r"\bdot\b", ".", words.lower())).strip(".")


_LEAD = re.compile(r"^(?:no|nope|sorry|actually|um|uh|well|close|almost)[\s,.!]+")
_FIXES = [   # tried in order; each names the wrong piece (old), the right piece (new), or both
    re.compile(r"^(?:it(?: i|')?s )?not (?P<old>.+?)(?:,| but|;|\.) *(?:it(?: i|')?s )?(?P<new>.+)$"),          # not wide, wind
    re.compile(r"^(?:change|replace) (?P<old>.+?) (?:to|with) (?P<new>.+)$"),                                 # change wide to wind
    re.compile(r"^(?P<old>.+?) should be (?P<new>.+)$"),                                                     # wide should be wind
    re.compile(r"^(?:it(?: i|')?s |it should be |i said |i meant )?(?P<new>.+?),? (?:instead of|rather than|and not|not) (?P<old>.+)$"),
    re.compile(r"^(?:it(?: i|')?s|it should be|i said|i meant) (?P<new>.+)$"),                                # it's northwind
]


def correct_email(email: str, said: str) -> str | None:
    """Apply a spoken correction to the address that was heard: "it is northwind instead of northwide",
    "wind, not wide", "not wide, w i n d", "it's northwind". Works only on the heard address itself; it never
    consults account records. Returns None when the correction cannot be applied with confidence."""
    t = said.lower().strip().rstrip(".!?")
    while _LEAD.match(t):
        t = _LEAD.sub("", t, count=1)
    for rx in _FIXES:
        m = rx.match(t)
        if not m:
            continue
        g = m.groupdict()
        old, new = _fragment(g.get("old") or ""), _fragment(g.get("new") or "")
        if not new or new == old:
            continue
        parts = re.findall(r"[a-z0-9]+", email)
        fixed = None
        if old and old in email:
            fixed = email.replace(old, new, 1)
        else:                       # the wrong piece was itself misheard: use the closest piece of the address
            key = old or new
            score, part = max((SequenceMatcher(None, key, part).ratio(), part) for part in parts)
            if score >= 0.6 and part != new and (not old or len(new) >= len(part) - 2):
                fixed = re.sub(rf"(?<![a-z0-9]){re.escape(part)}(?![a-z0-9])", new, email, count=1)
        if fixed and fixed != email and _EMAIL.fullmatch(fixed):
            return fixed
    return None
