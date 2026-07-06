import requests
import json

resp = requests.get(
    "https://meri.digitraffic.fi/api/port-call/v1/port-calls",
    params={"mmsi": 230664000},
    headers={"Accept": "application/json", "Digitraffic-User": "FerryDelayThesis/1.0"},
    timeout=30
)

calls = resp.json().get("portCalls", [])
turku = [c for c in calls if c.get("portToVisit") == "FITKU"]

print(f"Total calls: {len(calls)}")
print(f"Turku calls: {len(turku)}")
print()

for i, c in enumerate(turku[:5]):
    print(f"--- Record {i+1} ---")
    print(f"  vesselName : {c.get('vesselName')}")
    print(f"  portToVisit: {c.get('portToVisit')}")
    print(f"  nextPort   : {c.get('nextPort')}")
    print(f"  prevPort   : {c.get('prevPort')}")
    areas = c.get("portAreaDetails", [])
    if areas:
        a = areas[0]
        print(f"  eta (sched arr): {a.get('eta')}")
        print(f"  ata (actual arr): {a.get('ata')}")
        print(f"  etd (sched dep): {a.get('etd')}")
        print(f"  atd (actual dep): {a.get('atd')}")
    print()
