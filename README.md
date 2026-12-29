# ShakeyBot

ShakeyBot is a UCI chess engine written in C++.

The latest stable release is [ShakeyBot v2.1.0](https://github.com/djcollins/ShakeyBot/releases/tag/v2.1.0). It uses a HalfKP NNUE-style neural evaluator by default, with a quantized accumulator backend for tournament play.

The default release model is:

```text
models/halfkp_wp_h512_e6_13b_clip30_quant.txt
```

That model is distributed in the GitHub Release package, not tracked directly in the source repository.

Release assets are available for Windows x64 and Linux x64 in baseline, runtime-dispatch (`auto`), AVX2, and AVX512 variants. The `auto` build is the normal choice when host CPU capabilities are not known in advance.

## Project Layout

- `apps/fast_engine_uci.cpp` - UCI frontend executable entry point
- `src/` - engine/search/eval/transposition implementation
- `include/fast_engine/` - public engine headers
- `external/chess.hpp` - chess move generation/types dependency
- `models/` - release-model notes; model files are shipped in release assets
- `docs/` - architecture notes and benchmark helper
- [training/](training/README.md) - local HalfKP training, validation and quantization
- `Makefile` - cross-platform build (Windows + Linux)

## Build

### Windows (WinLibs / MinGW)

From the project root:

```powershell
mingw32-make.exe
```

Release build:

```powershell
mingw32-make.exe MODE=release CPU=auto
```

Release builds enable link-time optimization by default. Pass `LTO=0` to disable it.

Output binary:

- `build/bin/ShakeyBot.exe`

Note: the Makefile copies MinGW runtime DLLs (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) into `build/bin` after link on Windows.

### Linux

```bash
make
```

Release build:

```bash
make MODE=release CPU=auto
```

Output binary:

- `build/bin/ShakeyBot`

### CPU Targets

Both platforms support the same release targets:

```text
CPU=baseline  Portable x86-64 build without AVX requirements
CPU=auto      Runtime AVX2/AVX512 dispatch (default)
CPU=avx2      AVX2-only build
CPU=avx512    AVX512-only build
```

### Clean

```bash
make clean
```

or on Windows:

```powershell
mingw32-make.exe clean
```

## Run

### Windows

```powershell
.\build\bin\ShakeyBot.exe
```

### Linux

```bash
./build/bin/ShakeyBot
```

## UCI Usage

ShakeyBot speaks standard UCI. Example manual session:

```text
uci
isready
ucinewgame
position startpos
go depth 12
```

Fixed-node searches are also supported:

```text
position startpos
go nodes 100000
```

You can also search from a FEN:

```text
position fen 5kb1/8/8/1K6/1P6/P7/8/8 w - - 3 59
go depth 15
```

Stop / exit:

```text
stop
quit
```

The public UCI surface is intentionally limited to normal operational controls: hash size, pondering, move overhead, fallback search depth, evaluation backend/model selection, and Syzygy configuration. Internal evaluation and search-tuning handlers remain available for development and regression scripts but are not advertised to GUIs.

## Smoke Test

After a release build, run the UCI, parser, node-limit, ponder, and accumulator checks with:

```powershell
python docs/uci_smoke_test.py --engine build/bin/ShakeyBot.exe
```

Pass `--skip-neural` when testing a source-only build without the release model.

## Syzygy Tablebases

ShakeyBot v2.1.0 supports optional Syzygy 3-5 piece tablebases through Fathom. Tablebase files are supplied as a separate release asset because of their size.

By default, the engine looks for this directory beside or above the executable:

```text
Zyzygy_EGTB_345/
```

The location and probe behavior can also be configured using `SyzygyPath`, `SyzygyProbeLimit`, and `SyzygyRootProbe`.

## Rated Strength

ShakeyBot v2.1.0 is independently listed on the [CCRL 40/15 rating list](https://computerchess.org.uk/4040/) with the following result as of August 20, 2026:

```text
Rating: 3161 Elo
Rank:   217
Error:  +26 / -26 Elo
Games:  394
Score:  57.4%
```

Ratings and ranks change as CCRL adds games and recalibrates the list. The linked CCRL page is authoritative for the latest result.

### Model History

- v2.0.0 used `halfkp_wp_h512_e15_500m_clip30_quant.txt`, trained from roughly 500 million natural source positions.
- v2.1.0 uses `halfkp_wp_h512_e6_13b_clip30_quant.txt`, retaining the HalfKP `40960 -> 512 -> 1` shape while training from about 3.7 billion natural Lichess-derived source positions expanded to approximately 13 billion training rows.
- Natural game-position data transferred substantially better to tournament play than synthetic, hand-shaped position distributions.

## Notes

- Search and evaluation are currently organized as thin orchestrators (`src/search.cpp`, `src/evaluation.cpp`) that include internal module fragments under `src/search/*.inc` and `src/eval/*.inc`.
- Engine options are exposed via UCI `setoption` in `apps/fast_engine_uci.cpp`.
- `main` contains post-v2.1.0 throughput and UCI-correctness hardening; tagged release behavior remains available under `v2.1.0`.
