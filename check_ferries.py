import requests

ferries = {
    230664000: "Viking Glory",
    230985000: "Mariella",
}

for mmsi, name in ferries.items():
    resp = requests.get(
        "https://meri.digitraffic.fi/api/port-call/v1/port-calls",
        params={"mmsi": mmsi},
        headers={"Accept": "application/json", "Digitraffic-User": "FerryDelayThesis/1.0"},
        timeout=30
    )
    calls = resp.json().get("portCalls", [])
    turku = [c for c in calls if c.get("portToVisit") == "FITKU"]
    print(f"{name}: {len(calls)} total | {len(turku)} at Turku")

    for c in turku[:3]:
        areas = c.get("portAreaDetails", [])
        if areas:
            a = areas[0]
            etd = a.get("etd")
            atd = a.get("atd")
            print(f"  etd={etd}  atd={atd}  has_delay={etd is not None and atd is not None}")
