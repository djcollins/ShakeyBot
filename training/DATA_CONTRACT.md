# ShakeyBot Training Data Contract

Contract version: **1**

## Raw row

Every source file is UTF-8 CSV with this exact header:

```text
board,cp
```

When a directory is supplied, every top-level `*.csv` file is consumed in
sorted order. Put only intended source CSVs in that directory; preprocessors do
not silently filter by historical filename prefixes.

Each subsequent row contains a complete six-field FEN followed by a finite
floating-point evaluation. Despite the historical column name `cp`, the raw
value is measured in **pawns**. `1.25` means `+125 cp`.

The label is always from **White's point of view**:

- positive: White is better;
- negative: Black is better;
- zero: equal;
- side to move does not change the label sign.

Source producers must record engine/version, search limit or static-evaluation
method, mate-score conversion, selection method, source-game identity when
available, and archive checksums. Datasets with unknown label provenance may
be analysed but may not become a production training source.

Copy `training/provenance.template.json` for each source dataset version. The
audit report binds that provenance to actual CSV byte sizes and SHA-256 hashes.

## Accepted positions and labels

Preprocessing rejects and counts:

- malformed or incomplete FENs;
- illegal king, pawn, material, castling, or en-passant state;
- positions where both kings are checked or the side not to move is checked;
- missing, non-numeric, NaN, or infinite labels.

Mate values must be converted by the source producer to a documented finite
White-POV pawn value. Mate strings such as `#5` are not valid raw labels.

The local Lichess depth-4 producer checks legal moves before search. With
no legal moves, a checked White king scores −30 pawns, a checked Black
king scores +30 pawns and stalemate scores zero. Playable checks receive
the same depth-4 search as other playable positions. A searched mate in
N moves uses the existing magnitude of (3000 − |N|) / 100 pawns, positive
for a White win and negative for a Black win. These are producer settings.
They do not change the on-disk schema or the trainer's target transformation.

### Corrected Lichess volumes

ShakeyBotData correction policy v1 groups literal six-field FENs within
each volume. If the highest and lowest scores differ by at least 100 cp,
replace every occurrence with one fresh depth-6 evaluation, retaining
the same terminal handling. Keep smaller variations. The producer records
the policy and final CSV hashes in `provenance.json`. Each corrected CSV
retains the original header and White POV. The trainer needs no patch files.

When supplied this provenance, the audit checks the hashes of the input
CSVs against the volume and counts full-FEN groups still spanning at least
100 cp. This policy uses integer centipawns and treats clocks and symmetry
variants as distinct. Symmetry and validation split invariants still apply.
Other datasets retain the original first-label and symmetry conflict checks.

## Target transformation

For `cp_clip`:

```text
target_cp   = raw_pawns * 100
target_norm = clamp(target_cp, -clip_cp, +clip_cp) / clip_cp
```

For legacy `pawn_linear`:

```text
target_norm = clamp(raw_pawns, -clip_pawns, +clip_pawns) / label_pawn_scale
```

Production manifests record the mode and all scale/clip parameters. Training
must reject incompatible or incomplete manifests.

## Symmetry invariants

- Vertical color inversion swaps colors and side to move and negates the label.
- Horizontal reflection preserves colors, side to move, and label.
- Horizontal reflection is not generated when castling rights are present.
- All generated symmetry variants belong to the same dataset split.

## Train/validation split

The split group is the lexicographically smallest piece placement among the
original, vertical color inversion, and—when enabled—both horizontal variants.
Move counters, side to move, castling, and en-passant fields do not create a
new group.

The canonical split algorithm is:

```text
bucket = FNV-1a-64(UTF-8 canonical placement) mod 1000
validation iff bucket < validation_permille
```

Name recorded in manifests: `fnv1a64_canonical_symmetry_v1`.

## Production approval gates

- Python serial, Python parallel, and C++ HalfKP preprocessing agree.
- Exact and symmetry-equivalent boards cannot cross splits.
- Rejected rows, clipping, distributions, source metadata, and SHA-256 hashes
  are present in the audit report.
- A representative pilot preprocess and training run completes successfully.

## Required workflow

Audit every source archive before preprocessing:

```text
python training/dataset_audit.py --input <csv-or-directory> \
  --report <audit.json> --provenance <provenance.json> \
  --require-provenance --validation-permille 50 \
  --augment-horizontal-flip
```

For archives larger than the default two-million-key in-memory duplicate
index, pass `--duplicate-db <path.sqlite>` to guarantee complete exact and
symmetry-duplicate tracking. Production audits fail by default on any rejected
row or conflicting label. Optional clipping and minimum-size gates are exposed
as command-line arguments. Set dataset-specific limits for clipping, absolute
label mean, side-to-move balance, and minimum validation rows after reviewing a
representative report; do not invent universal distribution thresholds.

Run the complete golden suite after changing preprocessing or targets:

```text
python training/run_dataset_correctness_tests.py
```

The suite compares row contents, target values, and split membership across
Python serial, Python parallel, and the release-built C++ HalfKP preprocessor.
Pass `--cpp-binary <path>` when it is not in the default tool build directory.

Contract v1 changes Python preprocessing from its historical BLAKE2 split to
the FNV-1a split already used by the C++ preprocessor. Do not combine shards
or validation results produced under the two algorithms. Regenerate shards
from audited source CSVs; training rejects legacy or incomplete manifests.

On a JAX-capable training machine, run the bounded end-to-end approval pilot:

```text
python training/run_dataset_pilot.py --input <csv-dir> \
  --provenance <provenance.json> --work-dir <empty-pilot-dir>
```

The pilot refuses a failed audit, verifies every audited checksum again after
preprocessing, binds the audit hash into the shard manifest, and runs a small
one-epoch train. Review `audit.json` before allowing full preprocessing.
