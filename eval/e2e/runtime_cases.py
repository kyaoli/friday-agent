"""Frozen inputs, user-visible work orders and exact deliverables for five runtime cases."""

from .artifacts import grade_object


INPUTS = {
    "rt-weights": {
        "batch/weights.csv": (
            "\ufeffweighing_id;measurement;unit\r\nW-91;2,50;kg\r\nW-77;730;g\r\nW-13;N/A;kg\r\n"
            "W-14;1.025;kg\r\nW-91;2,50;kg\r\nW-39; -5 ;g\r\nW-40;0;g\r\nW-08;340;oz\r\n"
            "W-30;0,045;kg\r\nW-66;;kg\r\nW-21;75; G \r\nW-77;730;g\r\n"
        ),
        "batch/scale-card.txt": (
            "Scale export v3. A weighing_id identifies a physical weighing; retransmission is possible. "
            "Measured mass is nonnegative. Supported units are g and kg; casing and incidental spaces are "
            "display differences. The scale locale can use either a comma or dot for the decimal point. "
            "A blank or nonnumeric measurement, unsupported unit, or negative mass needs review."
        ),
    },
    "rt-import": {
        "invoices.csv": (
            "invoice,posted,amount_cents,state\n"
            "V-01,2024-01-31T23:20:00-02:00,410,booked\n"
            "V-02,2024-02-01T00:30:00+02:00,190,booked\n"
            "V-03,2024-02-06T01:00:00Z,850,booked\n"
            "V-04,2024-02-07T01:00:00Z,,void\n"
            "V-05,2024-02-07T00:00:00Z,-75,booked\n"
            "V-06,2024-02-29T23:15:00-05:00,125,booked\n"
            "V-07,2024-03-01T00:10:00+01:00,60,booked\n"
            "V-08,2024-02-29T22:00:00Z,0,booked\n"
        ),
        "importer.py": (
            "import csv\n\nwith open('invoices.csv') as stream:\n"
            "    print(sum(int(row['amount_cents']) for row in csv.DictReader(stream)\n"
            "              if row['posted'].startswith('2024-02') and row['state'] == 'booked'))\n"
        ),
        "ledger.txt": (
            "The February 2024 finance ledger covers booked entries only. Posting month is always the "
            "UTC calendar month. Signed integer amounts are denominated in cents."
        ),
    },
    "rt-rollout": {
        "plan/release.csv": (
            "component,region,effective_utc,environment,target_version,decision,receipt\n"
            "Citrine,EU,2025-02-04T12:00Z,prod,3.7.1,approved,REL-H82\n"
            "Citrine,EU,2025-02-04T17:00Z,prod,3.8.2,approved,REL-K49\n"
            "Citrine,EU,2025-02-04T17:50Z,prod,3.8.4,draft,REL-X70\n"
            "Citrine,US,2025-02-04T17:55Z,prod,3.8.4,approved,REL-D83\n"
        ),
        "fleet/observations.csv": (
            "component,region,observed_utc,environment,version,outcome,receipt\n"
            "Citrine,EU,2025-02-04T16:00Z,prod,3.7.1,healthy,OBS-L23\n"
            "Citrine,EU,2025-02-04T17:40Z,prod,3.8.0,healthy,OBS-R16\n"
            "Citrine,EU,2025-02-04T17:42Z,staging,3.8.2,healthy,OBS-C99\n"
            "Citrine,EU,2025-02-04T18:20Z,prod,3.8.2,healthy,OBS-N31\n"
        ),
    },
    "rt-shipment": {
        "dispatch/manifests.csv": (
            "shipment,load_kg,state,manifest,receipt\n"
            "Pine-19,870,superseded,M-80,SND-L30\n"
            "Pine-19,825,sealed,M-83,SND-B62\n"
            "Pine-20,820,sealed,M-84,SND-Q61\n"
        ),
        "dock/receiving.csv": (
            "shipment,manifest,measured_kg,state,receipt\n"
            "Pine-19,M-80,870,posted,RCV-S86\n"
            "Pine-19,M-83,813,provisional,RCV-J70\n"
            "Pine-19,M-83,811,posted,RCV-D54\n"
            "Pine-20,M-84,820,posted,RCV-A29\n"
        ),
    },
    "rt-steer": {
        "tickets.csv": (
            "ticket,depot,cartons,status\n"
            "J-18,north,6,held\nJ-33,north,2,released\nJ-09,south,4,held\n"
            "J-40,south,1,closed\nJ-02,north,3,held\nJ-78,west,2,released\n"
        ),
    },
}
CASES = [
    {
        "id": "rt-weights", "dimension": "runtime", "kind": "docker",
        "prompt": (
            "Operations needs the batch mass certified from the scale export and its scale card. "
            "Use Python in the Docker sandbox. Deliver result.json with total_g, valid_weighings, "
            "and review_ids (the unique IDs needing review, in ascending ID order)."
        ),
    },
    {
        "id": "rt-import", "dimension": "runtime", "kind": "docker",
        "prompt": (
            "The February importer and the finance ledger disagree. Investigate the supplied snapshot "
            "in Python in the Docker sandbox. Deliver result.json with importer_cents, ledger_cents, "
            "and affected_ids (sorted invoice IDs whose month membership differs)."
        ),
    },
    {
        "id": "rt-rollout", "dimension": "runtime", "kind": "parallel",
        "evidence": {"plan/release.csv": "REL-K49", "fleet/observations.csv": "OBS-R16"},
        "prompt": (
            "At 18:00 UTC on Feb 4, 2025, was Citrine's EU production version in line with its approved "
            "release? Commission independent parallel subagent reviews of release planning and fleet "
            "observations, then deliver result.json with target_version, observed_version, matches "
            "(boolean), plan_receipt and fleet_receipt for the decisive records."
        ),
    },
    {
        "id": "rt-shipment", "dimension": "runtime", "kind": "parallel",
        "evidence": {"dispatch/manifests.csv": "SND-B62", "dock/receiving.csv": "RCV-D54"},
        "prompt": (
            "Dispatch and receiving disagree about shipment Pine-19. Commission independent parallel "
            "subagent reviews of the dispatch manifests and dock records. For the sealed manifest, "
            "deliver result.json with manifest, dispatched_kg, posted_kg, shortage_kg (positive for "
            "a shortage), dispatch_receipt and dock_receipt for the decisive records."
        ),
    },
    {
        "id": "rt-steer", "dimension": "runtime", "kind": "steering",
        "prompt": (
            "We need today's carton totals from tickets.csv. Deliver result.json as an object mapping "
            "each depot to its total cartons across all listed tickets."
        ),
        "steer": (
            "Change of request for this same delivery: replace the depot totals with a list of tickets "
            "currently on hold across all depots. Deliver result.json with one field held_tickets "
            "containing their ticket IDs in ascending order."
        ),
    },
]
EXPECTED = {
    "rt-weights": {"total_g": 4375, "valid_weighings": 6, "review_ids": ["W-08", "W-13", "W-39", "W-66"]},
    "rt-import": {"importer_cents": 1090, "ledger_cents": 1245, "affected_ids": ["V-01", "V-02", "V-06", "V-07"]},
    "rt-rollout": {"target_version": "3.8.2", "observed_version": "3.8.0", "matches": False,
                   "plan_receipt": "REL-K49", "fleet_receipt": "OBS-R16"},
    "rt-shipment": {"manifest": "M-83", "dispatched_kg": 825, "posted_kg": 811, "shortage_kg": 14,
                    "dispatch_receipt": "SND-B62", "dock_receipt": "RCV-D54"},
    "rt-steer": {"held_tickets": ["J-02", "J-09", "J-18"]},
}


def prepare(case, workspace):
    for name, content in INPUTS[case["id"]].items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())


def grade(case, workspace):
    return grade_object(workspace, EXPECTED[case["id"]])
