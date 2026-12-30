# ShakeyBot streaming trainer

Follow the [training setup](../README.md) first. Run these commands from PowerShell in the ShakeyBot checkout. The trainer consumes prepared archives. Downloading games and evaluating positions are separate tasks.

## Run once across the chosen archives

```powershell
.\training\wsl.cmd train start
.\training\wsl.cmd train status --watch
.\training\wsl.cmd train stop
.\training\wsl.cmd train resume
.\training\wsl.cmd train verify
```

Use a second terminal for status and stop. `start` takes a snapshot of the sorted `lichess-d4-*.7z` files currently in `ShakeyBotData/output/lichess-depth4/archives`. It never reads unsealed staging data or starts a new download. To train one epoch across five volumes, have all five sealed before starting. Later archives stay outside the frozen run.

The default run lives at `~/shakeybot-work/checkpoints/stream` inside Ubuntu. Supply the same `--run-dir` to every command for a named run. Relative paths resolve from the checkout. Use Linux paths for absolute paths. Each new experiment needs an empty run directory. Keep the original input files and their checksums in place until the run is finished.

For a specific order, repeat `--archive` on start. An optional audit can precede training.

```powershell
.\training\wsl.cmd train audit --archive out/archives/lichess-d4-00001.7z --run-dir out/my-test
.\training\wsl.cmd train resume --run-dir out/my-test
.\training\wsl.cmd train verify --run-dir out/my-test
```

Use disjoint input volumes within a run. The verification command compares the frozen parameters against the engine's float HalfKP loader. It leaves the active engine model unchanged.

## E1 · Training-time HalfKP factorisation

The default trainer still writes version 1 runs. Opt into E1 with
`--factorisation psqt-v1` on `start` or `audit`. Use a fresh output directory.
For example, from PowerShell with a single archive and a completed control run
in `out/control`, check the configuration first.

```powershell
$e1 = @('--archive', 'out/archives/lichess-d4-00001.7z', '--run-dir', 'out/e1', '--factorisation', 'psqt-v1', '--baseline-dir', 'out/control')
.\training\wsl.cmd train start @e1 --dry-run
.\training\wsl.cmd train start @e1
```

The dry run checks settings and checksum sidecars without opening the archives
or creating a run. The optional `--baseline-dir` reads the control's `run.json`
and `result.json`. Only archive locations, the run format and factorisation may
differ. The actual run verifies archive contents, compares every audit count
and expected update count before training, then checks the final update count.
The copied control values stay in the run configuration across restarts.

Each of the 64 king squares has 640 HalfKP features. E1 adds one shared
640 × H table to every king block in the first layer. Both perspectives use
the same table after orientation. The table starts at zero so the seeded
initial predictions match the control. AdamW updates both the original weights
and the shared weights. Version 2 checkpoints store them separately with both
sets of optimiser moments. Resume with just the run directory.

```powershell
.\training\wsl.cmd train resume --run-dir out/e1
```

The final export merges the tables in float32. Quantise this merged file once
using the existing tool. It uses the standard White-POV model format and the
same engine executable. The verification command compares the C++ evaluation
against independently indexed checkpoint weights. It reports activation
saturation and estimates default int16 rounding error on the same positions.

```bash
bash training/wsl.sh train verify --run-dir out/e1
python training/halfkp_train.py quantize --input out/e1/halfkp_model.txt --output out/e1/halfkp_quant.txt
```

## F1 · Side to move first

Start from a completed E1 run. Supply the same archives in E1 order.
This example only checks configuration and the pinned checkpoint.

~~~powershell
$f1 = @('--run-dir', 'out/f1-1b-d4', '--archive', '../ShakeyBotData/output/lichess-depth4/archives/lichess-d4-00001.7z', '--factorisation', 'psqt-v1', '--stm-first', '--baseline-dir', 'out/e1-1b-d4')
.\training\wsl.cmd train start @f1 --dry-run
~~~

Omit `--dry-run` when ready to train. Resume uses saved settings.
Keep the E1 checkpoint and its run, result and audit records available.
Use a fresh destination for each verified model.

~~~powershell
.\training\wsl.cmd train resume --run-dir out/f1-1b-d4
.\training\wsl.cmd train verify --run-dir out/f1-1b-d4 --quantize-to models/halfkp_stm_h512_e1_1b_d4_fact_quant.txt
~~~

F1 uses run version 5, with the original stream layout, occurrence cap, shuffle,
augmentation and training budget. A stored turn of 1 means White and 0 means Black.
Both accumulators stay in physical White, Black order. Only the direct H512 CReLU
head sees mover, opponent order. Optimise its raw score against the stored White
target negated for Black. Fold the shared PSQT table as in E1. Colour inversion
with a turn flip produces an equivalent mover example. Keep these examples for
equal exposure. Full validation compares White scores before manual tempo on
identical F1 and E1 rows. Paired metrics include signed error (prediction
minus target) by turn and material.

The float and integer contracts are `SHAKEYBOT_HALFKP_STM_V1` and
`SHAKEYBOT_HALFKP_STM_QUANT_V1`. Both require 40,960 features, H512, one direct
head and 1,200 cp output scale. Use the F1 executable for both tournament entries.
Legacy WP models retain White-first order, including deeper networks. The public
White evaluator reverses the raw F1 sign for Black. Both engines then apply the
same phase-dependent tempo when returning a score to search. KPK and configured
heuristic fallbacks keep their existing precedence.

Verification uses up to 256 retained validation FENs of each turn from the first
100,000 source positions, excluding terminal positions and three-piece endings.
It checks an independent unfolded predictor, the engine and applied tempo.
The separate tempo diagnostic compares raw and adjusted errors with fixed weights.
Int16 publication requires exact integer engine parity, average difference from
rounded float at most 0.5 cp and maximum at most 2 cp on this sample.

For the optional fixed-node comparison, run
`python -m training.streaming.benchmark_stm --help` from the checkout.
Supply the two executables, original E1 int16 file, pilot F1 int16 file and
a fresh JSON output path. Synthetic comparison models use zero bias and
opposite weights on the two halves. Swapping inputs and reversing the sign
preserves the White score, keeping search trees fixed.

## Data and model

- Inputs are corrected 7-Zip volumes with SHA-256 sidecars and producer provenance. Each solid group is read into bounded RAM and checked for size, order, CRC, member digest and decompressor success before release. The archive reader has a 512 MiB limit per uncompressed group. No CSV extraction directory is needed.
- The second correction scan marks occurrence five onwards of each exact six-field FEN, in source order. The producer stores a SHA-256-bound bitmap in `skip_after_four_v1.bin`. Ordinal zero is the least significant bit of the first byte. Headers and game indexes do not advance the ordinal. Bits refer to the final CSVs, which preserve every row. One billion rows need 125,000,000 bytes before compression. Masks reset per volume. Earlier corrected volumes require the optional two-pass scanner to rebuild this map in RAM.
- The preflight checks CSV hashes, source counts, board validity, integral centipawns, mate and stalemate scores, split totals, clipping and augmentation. It trusts the verified producer's conflict-correction provenance for new volumes. The legacy fallback also rejects unresolved full-FEN spreads of at least one pawn. Audits are bound to the input ledger and encoder build.
- The validation target is 50 buckets per thousand using `fnv1a64_canonical_symmetry_v1`. The split and known small feature overlap are unchanged. The first four occurrences are retained in either split. Every retained position produces the original and colour-inverted variants. Horizontal reflection and its colour inverse require no castling rights.
- C++ reads chunks of up to 10,000 source rows. Twenty worker threads call the same native encoding and transformation functions as the reference preprocessor. Workers write directly into Python-owned NumPy buffers with 188 bytes per example. Outstanding work is bounded, and the consumer always sees source order before shuffling.
- Shuffle each window of 25 chunks independently using PCG64 keyed by seed, volume index and starting source row. Window boundaries follow complete chunks. Up to one future window is prepared while the GPU uses the current one. Partial 65,536-example batches carry across windows and volumes. The final batch is padded once. A loss mask excludes padding and divides by the actual example count.
- H512, White POV, float32, a ±1,200 cp training clip, Huber delta 0.1, AdamW at 0.001 with weight decay 0.00001. The optimizer spans the entire epoch. The public engine converts the White score for Black and applies tempo. F1 changes the output order and training perspective as described above.
- Quick checks use a fixed sample of up to about 65,536 held-out examples across the input list. The final validation pass reads the archives again with the final weights frozen. MAE is the global sum of absolute differences from clipped targets in centipawns divided by actual examples. Six material buckets are reported separately. Each training example contributes one update opportunity, regardless of the extra audit and validation reads.

## Recovery and outputs

A stop request or Ctrl+C takes effect at a safe boundary. On power loss, resume from the last valid checkpoint. The default checkpoint interval is 300 seconds plus volume boundaries and controlled pauses. If interrupted during a window, only work since the last durable checkpoint needs replay. GPU arithmetic can differ slightly across runs.

| File | Purpose |
|---|---|
| `run.json` | Ordered inputs, hashes, model and shuffle settings |
| `status.json`, `events.jsonl` | Current phase and history, counts, rates, process RSS and available GPU telemetry |
| `audit-*.json` | Per-volume checks, counts, quick sample offsets and restart cursor |
| `checkpoint-[01].npz` and matching JSON | Two rotating generations of parameters, optimizer state, step, committed cursor, loss totals and carry. These are recovery files. No feature shards are created. |
| `validation.json` | Restartable frozen-model error sums, counts and cursor |
| `halfkp_model.txt`, `result.json` | Verified float export, digests, total training loss and final validation metrics |

Resume verifies the source hashes and checkpoint generation. Completed CPU work ahead of the committed cursor can be safely regenerated. If the newest checkpoint payload is damaged, recovery tries the previous generation. An interrupted validation uses its own saved progress and never advances AdamW. Archiving, operating system caching, JAX and checkpoints use memory or disk in addition to the training buffers.

## Tests and local files

```powershell
.\training\wsl.cmd train test
.\training\wsl.cmd data
.\training\wsl.cmd gpu
```

Tests generate small archives from synthetic positions and compare uninterrupted and resumed GPU runs. The launcher compiles the encoder against the engine's own `external/chess.hpp`. A separate legacy test runs when the optional scanner is installed. To support volumes without occurrence masks, provide the scanner at `$SHAKEYBOT_WORK/build/halfkp/scan` or its source at `$SHAKEYBOT_DATA/cpp/conflict_scan.cpp`. Current volumes include masks.

Checkpoint and audit identities include the native encoder's binary digest. Keep the same encoder build while resuming an experiment. Use a new run directory when changing it.
