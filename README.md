# What Does Privacy Cost? Bloom-Filter Encoding for Privacy-Preserving Record Linkage

Code, data loading, and scripts that produce every number and figure in the paper.

## What it measures

Privacy-preserving record linkage (PPRL) matches records about the same person across two
organizations without exchanging identifiers in the clear. A widely used method encodes each
record's q-grams into a Bloom filter with keyed hashing (Schnell et al., 2009) and compares
filters with the Dice coefficient. On the public Febrl benchmarks, comparing all pairs exactly:

| exp | question | data |
|---|---|---|
| E1  | encoding cost; threshold calibrated on a held-out half; 50% overlap (unmatched records) | Febrl-4, full + QID sets |
| E2  | CLK (L, k) sweep and attribute-level k sweep | Febrl-4, full set |
| E2m | match / non-match Dice ("collision floor"), fill-rate distribution | Febrl-4 |
| E2b | CLK sweep on a second dataset | Febrl-3 (deduplication) |
| E3  | controlled errors: uniform mix, skewed mix, single types; fixed-threshold transfer | Febrl-4 originals, QID set |
| E4  | XOR folding and BLIP: accuracy | Febrl-4, QID set |
| E5  | surname-value recovery by frequency alignment, oracle / independent / small / noisy auxiliary lists, label-free grouping | Febrl-4 |

Methods: `plain_record`, `plain_field` (plaintext Dice, record-level and attribute-averaged),
`clk` (record-level Bloom filter), `field_bf` (one filter per attribute; shared or per-attribute k).
The social security number in Febrl is never used.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/run_all.py              # E1, E2m, E2b, E3, E4, E5  (~20 min on one core)
python experiments/run_all.py --only E2    # long parameter sweep    (~30 min)
python experiments/make_figures.py         # figures/
cd paper && latexmk -pdf paper.tex         # paper
```

`results/environment.txt` records the Python, NumPy and machine used. Accuracy numbers are
deterministic given the seeds; timings depend on the machine.

## Layout

```
pprl/data.py        Febrl-4 loader, attribute sets, controlled error generator
pprl/encode.py      q-grams, keyed double hashing, CLK / field-level filters, XOR fold, BLIP
pprl/compare.py     exact all-pairs Dice (packed bits + popcount; sparse plaintext)
pprl/evaluate.py    best-threshold F1, average precision, one-to-one (mutual best match) F1
experiments/        run_all.py (E1-E5), make_figures.py
```

## Notes and limitations

- Febrl data are synthetic. Real registries have different name and error distributions.
- The frequency attack measures attribute-value recovery, not re-identification, and is one
  simple method; stronger cryptanalysis (pattern mining, graph matching) is out of scope.
- Keys are fixed strings per seed for reproducibility; a deployment would use a secret key.
