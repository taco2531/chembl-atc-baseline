"""Predict a drug's ATC anatomical main group from its structure."""
import csv
from collections import Counter

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

RDLogger.DisableLog("rdApp.*")
SEED, MIN_PER_CLASS = 42, 20

ATC = {"A": "Alimentary/metabolism", "B": "Blood", "C": "Cardiovascular",
       "D": "Dermatologicals", "G": "Genito-urinary", "H": "Hormones",
       "J": "Anti-infectives", "L": "Antineoplastic/immune", "M": "Musculo-skeletal",
       "N": "Nervous system", "P": "Antiparasitic", "R": "Respiratory",
       "S": "Sensory organs", "V": "Various"}

# --- load and featurize -----------------------------------------------------
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
X, y, seen = [], [], set()

for row in csv.DictReader(open("drugs.csv")):
    mol = Chem.MolFromSmiles(row["smiles"])
    if mol is None:
        continue
    canon = Chem.MolToSmiles(mol)
    if canon in seen:          # drop duplicate structures (salts, re-registrations)
        continue
    seen.add(canon)
    X.append(np.array(gen.GetFingerprint(mol)))
    y.append(row["atc_group"])

X, y = np.array(X), np.array(y)

# drop classes too small to appear in every CV fold
counts = Counter(y)
keep = np.array([counts[g] >= MIN_PER_CLASS for g in y])
X, y = X[keep], y[keep]
print(f"{len(y)} drugs, {len(set(y))} classes")
for g, n in Counter(y).most_common():
    print(f"  {g}  {ATC[g]:<24} {n}")

# --- cross-validated evaluation --------------------------------------------
clf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                             n_jobs=-1, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
pred = cross_val_predict(clf, X, y, cv=cv, n_jobs=1)

baseline = Counter(y).most_common(1)[0][1] / len(y)   # always guess biggest class
print(f"\naccuracy        {accuracy_score(y, pred):.3f}")
print(f"majority base   {baseline:.3f}")
print(f"macro F1        {f1_score(y, pred, average='macro'):.3f}")

# --- where does it get confused? -------------------------------------------
labels = sorted(set(y))
cm = confusion_matrix(y, pred, labels=labels)
np.fill_diagonal(cm, 0)
print("\nmost common confusions (true -> predicted):")
for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:5], cm.shape)):
    print(f"  {ATC[labels[i]]} -> {ATC[labels[j]]}: {cm[i, j]}")