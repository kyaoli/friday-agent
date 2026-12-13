"""The immutable ledger doubles as an outbox. No second delivery flag to reconcile."""

from contextlib import closing
import json
from uuid import uuid4


def envelope(sender, recipient, kind, content):
    return {"message_id": uuid4().hex, "sender": sender.name, "recipient": recipient.sid,
            "kind": kind, "content": content, "activation_id": sender.activation}


def pending(store, sid):
    with closing(store._connect()) as db:
        rows = db.execute("""
            SELECT json_remove(s.data, '$.turn') FROM events s
            WHERE s.type='agent/message_sent' AND json_extract(s.data,'$.recipient')=?
              AND NOT EXISTS (
                SELECT 1 FROM events r WHERE r.session_id=? AND r.type='agent/message_received'
                 AND json_extract(r.data,'$.message_id')=json_extract(s.data,'$.message_id'))
            ORDER BY s.ts, s.session_id, s.seq
        """, (sid, sid))
        return [json.loads(row[0]) for row in rows]


def children(store, root):
    with closing(store._connect()) as db:
        rows = db.execute("""
            SELECT first.session_id, first.data, last.seq, last.type, last.data
            FROM events first JOIN events last ON last.session_id=first.session_id
              AND last.seq=(SELECT MAX(seq) FROM events e WHERE e.session_id=first.session_id
                 AND e.type IN ('agent/spawned','agent/started','agent/completed','agent/failed',
                                'agent/cancelled','agent/closed'))
            WHERE first.type='agent/spawned' AND json_extract(first.data,'$.root_session_id')=?
            ORDER BY first.ts
        """, (root,))
        return [(sid, json.loads(data), seq, kind, json.loads(last)) for sid, data, seq, kind, last in rows]
