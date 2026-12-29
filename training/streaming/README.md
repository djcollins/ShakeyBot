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

## B1 · Squared clipped ReLU on top of E1

B1 starts from the same random seed as E1 and trains from step zero.
It keeps the shared piece-square table, H512, White POV and direct scalar head.
Only the activation changes. Both perspectives use `clamp(x, 0, 1)²` after
summing the bias and all feature rows. The accumulators remain additive.

From the project root, compare one corrected depth-4 archive against a
completed E1 run. These PowerShell commands assume the paths shown.

```powershell
$b1 = @('--archive', '../ShakeyBotData/output/lichess-depth4/archives/lichess-d4-00001.7z',
        '--run-dir', 'out/b1-1b-d4', '--factorisation', 'psqt-v1',
        '--activation', 'screlu', '--baseline-dir', 'out/e1-1b-d4')
.\training\wsl.cmd train start @b1 --dry-run
.\training\wsl.cmd train start @b1
```

Version 3 stores the activation and factorisation in the run identity.
Versions 1 and 2 keep CReLU and their original checkpoint identities.
The control directory supplies E1's run, result and per-volume audit JSON.
The trainer compares archive hashes, settings, validation offsets, audit
totals and update count. It never loads E1 weights. The dry run checks
configuration and sidecars only. Resume a paused run with
`.\training\wsl.cmd train resume --run-dir out/b1-1b-d4`.

After training, verify and quantise in one step.

```powershell
.\training\wsl.cmd train verify --run-dir out/b1-1b-d4 --quantize-to models/halfkp_wp_h512_e1_1b_d4_fact_screlu_quant.txt
```

Keep the archive, final checkpoint and float export available. This command
checks the saved float model against an independent checkpoint evaluation,
folds the shared table in float32 and quantises once. It tests the written
file against integer predictions and both C++ evaluation paths before
publishing it. Look for `quant_engine_parity` set to `pass`. The output
path must be new. Omit `--quantize-to` to verify without producing a model.

The direct-head headers are `SHAKEYBOT_HALFKP_WP_SCRELU_V1` and
`SHAKEYBOT_HALFKP_WP_SCRELU_QUANT_V1`. For the quantised head, clamp
to [0, QA], square in 32 bits, then multiply by signed weights and sum
in 64 bits. Bias and divisor both use QA² × QW. Each scale is at most
32,768. Convert to 1,200 cp per unit, round ties away from zero, then
limit to ±30,000 cp. The engine selects the activation from the header.

Build a separate release executable with `mingw32-make -j6 MODE=release CPU=auto BUILD_DIR=out/b1-engine`
in a MinGW environment. Use `out/b1-engine/bin/ShakeyBot.exe` and
`neural_halfkp_quant_accum` for **both** models. Older binaries cannot load
SCReLU. Keep the E1 control model unchanged. Compare 1,000 colour-reversed
opening pairs at 10 seconds per 50 moves with 256 MB hash per engine.
Record the Cute Chess totals and PGN. A shortened match is provisional.

## Data and model

- Inputs are corrected 7-Zip volumes with SHA-256 sidecars and producer provenance. Each solid group is read into bounded RAM and checked for size, order, CRC, member digest and decompressor success before release. The archive reader has a 512 MiB limit per uncompressed group. No CSV extraction directory is needed.
- The second correction scan marks occurrence five onwards of each exact six-field FEN, in source order. The producer stores a SHA-256-bound bitmap in `skip_after_four_v1.bin`. Ordinal zero is the least significant bit of the first byte. Headers and game indexes do not advance the ordinal. Bits refer to the final CSVs, which preserve every row. One billion rows need 125,000,000 bytes before compression. Masks reset per volume. Earlier corrected volumes require the optional two-pass scanner to rebuild this map in RAM.
- The preflight checks CSV hashes, source counts, board validity, integral centipawns, mate and stalemate scores, split totals, clipping and augmentation. It trusts the verified producer's conflict-correction provenance for new volumes. The legacy fallback also rejects unresolved full-FEN spreads of at least one pawn. Audits are bound to the input ledger and encoder build.
- The validation target is 50 buckets per thousand using `fnv1a64_canonical_symmetry_v1`. The split and known small feature overlap are unchanged. The first four occurrences are retained in either split. Every retained position produces the original and colour-inverted variants. Horizontal reflection and its colour inverse require no castling rights.
- C++ reads chunks of up to 10,000 source rows. Twenty worker threads call the same native encoding and transformation functions as the reference preprocessor. Workers write directly into Python-owned NumPy buffers with 188 bytes per example. Outstanding work is bounded, and the consumer always sees source order before shuffling.
- Shuffle each window of 25 chunks independently using PCG64 keyed by seed, volume index and starting source row. Window boundaries follow complete chunks. Up to one future window is prepared while the GPU uses the current one. Partial 65,536-example batches carry across windows and volumes. The final batch is padded once. A loss mask excludes padding and divides by the actual example count.
- H512, White POV, float32, a ±1,200 cp training clip, Huber delta 0.1, AdamW at 0.001 with weight decay 0.00001. The optimizer spans the entire epoch. The public engine converts the White score for Black and applies tempo. The network architecture stays unchanged.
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
