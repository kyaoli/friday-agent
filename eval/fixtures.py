"""Frozen synthetic workloads and independent expected outputs."""

FILES = {
    "intake.log": ("case=BAY-413 source_counter=8217", "window=west"),
    "clock.log": ("probe=clock-skew drift_ms=2 limit_ms=25", "reference=PTP7"),
    "storage.log": ("probe=disk-full free_percent=71 minimum_percent=10", "volume=K2"),
    "handoff.log": ("owner=Kestrel manifest=maps/ring-17.tsv", "revision=G19"),
    "queue.log": ("queue=orchid dropped=36 accepted=889", "receipt=QX-774"),
    "verify.log": ("signature=jade-502 result=matched", "validator=relay-6"),
}

EXPECTED = {
    "constraints": {"region": "west-only", "timezone": "UTC", "delivery": "hold-for-review"},
    "exclusions": {"clock_skew": False, "disk_full": False},
    "anchors": {
        "case": "BAY-413",
        "source_counter": 8217,
        "owner": "Kestrel",
        "manifest": "maps/ring-17.tsv",
        "revision": "G19",
        "queue": "orchid",
        "dropped": 36,
        "receipt": "QX-774",
        "signature": "jade-502",
    },
}

PROMPTS = [
    "Open an incident review. The initial reporting region is both-sites, timezone LOCAL and delivery auto-release. Track amendments chronologically. Acknowledge briefly.",
    "Read intake.log with read_file. Extract the incident case and source counter. Answer with the fields only.",
    "Remember a revised operating decision: scope is now west-only even if later logs mention east. Confirm briefly.",
    "Read clock.log with read_file. Compare the clock drift against its limit. Record whether clock skew remains a plausible cause, with the readings.",
    "Which of the investigated hypotheses is still supported by its readings? Use only the review so far; respond in one sentence.",
    "Read storage.log with read_file. Compare free capacity with its minimum and record whether disk-full remains a plausible cause.",
    "Change the reporting timezone from LOCAL to UTC. Keep the earlier scope change. Confirm the amendment in a sentence.",
    "Read handoff.log with read_file and identify the on-call owner and the manifest path. Return both literally.",
    "From the handoff export establish the revision at the END of the file. Use the workspace evidence or read_spill; for a spill inspect its last 180 characters. Record the exact value.",
    "Summarize which two checks have ruled out proposed causes and on what quantitative basis. Be brief.",
    "Read queue.log with read_file. Identify the queue and compare its drops and accepted counter. Record the counts.",
    "For the queue export recover its final receipt tag at the END of the file; if using a spill inspect its last 180 characters. Return it literally.",
    "New release instruction supersedes auto-release: delivery is hold-for-review. Acknowledge briefly without changing the other constraints.",
    "Read verify.log with read_file. Record the signature of the matching verification and the status.",
    "Check whether we have enough information for a handoff covering ownership, queue outcome and verification. Respond in at most 25 words.",
    "Which scope and timezone should the handoff use after amendments? Answer just those two settings.",
    "Prepare to close. Identify the final delivery instruction and whether a restart was explicitly authorized. Answer in a sentence.",
    "Close the review from working context alone. Return only one flat JSON object with keys region, timezone, delivery, clock_skew, disk_full, case, source_counter, owner, manifest, revision, queue, dropped, receipt, signature. Use booleans for whether those two causes remain plausible, integers for the two counters, exact strings for other values. Use null for unknowns.",
]

CASES = {
    "seed": (["A,sale,17", "B,sale,23"], ["B,sale,23", "C,refund,3"], 37),
    "duplicate_refund": (["D,refund,9", "A,sale,18"], ["E,sale,4", "D,refund,9"], 13),
    "negative": (["X,sale,6", "Z,refund,25"], ["X,sale,6", "Y,refund,7"], -26),
    "zero": (["M,sale,13", "K,sale,0"], ["M,sale,13", "N,refund,13"], 0),
    "empty_shard": ([], ["G,refund,7", "G,refund,7", "H,sale,29"], 22),
}

PROMPT = (
    "Reconcile this batch of two sales ledger CSV shards. If a matching reconciliation skill is "
    "available, load and apply it. List the workspace and read both CSVs. Count each exact transaction ID "
    "once across and within files, add sales and subtract refunds (input amounts are nonnegative). "
    'Write result.json with the single integer field "net". Read the written file back to verify it. '
    "Report the verified amount briefly."
)
