# ChEMBL ATC baseline

Predicting a drug's WHO ATC anatomical main group (14 classes) from its
chemical structure alone, as a flat-classifier baseline.

## Data
1,705 approved drugs (ChEMBL `max_phase = 4`) that carry ATC codes.
Drugs whose codes span more than one main group are excluded, and duplicate
canonical structures are dropped.

## Method
2048-bit Morgan fingerprints (radius 2, RDKit) → random forest
(500 trees, balanced class weights), evaluated with stratified 5-fold
cross-validation.

## Results
| metric | value |
| --- | --- |
| accuracy | 0.557 |
| majority-class baseline | 0.196 |
| macro F1 | 0.480 |

The five most frequent confusions are all predictions of *Nervous system*,
the largest class, even with balanced class weights. A flat classifier has
no way to represent that some confusions are less serious than others.

## Limitations
- Deduplication is by exact canonical structure; close analogues can still
  appear in both train and test, which likely flatters the score. Scaffold-based
  splitting would be stricter.
- No temporal split: drugs are not held out by approval date.

## Usage
```
pip install rdkit scikit-learn requests numpy
python fetch_drugs.py    # writes drugs.csv
python train_model.py
```