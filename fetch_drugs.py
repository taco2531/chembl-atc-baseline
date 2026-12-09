"""Download approved drugs with ATC codes from ChEMBL -> drugs.csv"""
import csv, requests

URL = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
params = {"max_phase": 4, "limit": 1000, "offset": 0}

rows = []
while True:
    r = requests.get(URL, params=params, timeout=120)
    r.raise_for_status()
    page = r.json()
    for m in page["molecules"]:
        atc = m.get("atc_classifications") or []
        struct = m.get("molecule_structures") or {}
        smiles = struct.get("canonical_smiles")
        if not atc or not smiles:
            continue
        # keep only drugs whose ATC codes all start with the same letter,
        # so each drug has one unambiguous anatomical main group
        letters = {code[0] for code in atc}
        if len(letters) != 1:
            continue
        rows.append({
            "chembl_id": m["molecule_chembl_id"],
            "name": m.get("pref_name") or "",
            "smiles": smiles,
            "atc_group": letters.pop(),
        })
    print(f"fetched {params['offset'] + 1000}, kept {len(rows)}")
    if not page["page_meta"].get("next"):
        break
    params["offset"] += 1000

with open("drugs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["chembl_id", "name", "smiles", "atc_group"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} drugs to drugs.csv")