# HalfKP training

Start with [the streaming trainer](streaming/README.md) for one epoch across prepared 7-Zip volumes. It decodes and shuffles bounded windows in RAM. Run metadata, checkpoints, metrics and the final model go to disk. The network predicts a White-perspective score. The engine converts that score to the side to move and applies tempo.

## Set up Ubuntu

Use Ubuntu 24.04 with Python 3.12 and an NVIDIA GPU visible to JAX. On Windows, run the setup inside WSL2. Start at the repository root.

```bash
sudo apt-get install build-essential python3-venv 7zip
python3 -m venv "$HOME/.venvs/shakeybot"
source "$HOME/.venvs/shakeybot/bin/activate"
python -m pip install -r training/requirements-cuda13.txt
bash training/wsl.sh data
bash training/wsl.sh gpu
bash training/wsl.sh train test
```

Use `requirements-cuda12.txt` for a CUDA 12 environment. The archive reader needs `7zz` or `7za` on PATH. The checks use synthetic data and cover Python/C++ parity, training, export and checkpoint recovery. In Windows PowerShell, `.\training\wsl.cmd` runs the same commands in the `Ubuntu-24.04` distribution.

The optional `bash training/wsl.sh engine` smoke test runs the neural accumulator check when the [release model](../models/README.md) is installed. The training tests above need no release model.

## Run an experiment

Use a separate branch and an empty run directory per experiment. Record the Git commit, environment, input checksums, seed and metrics with the run. Tag the commit to reproduce the code later. To keep independent builds, set `SHAKEYBOT_WORK` separately in each Ubuntu shell. It defaults to `$HOME/shakeybot-work`. Set `SHAKEYBOT_VENV` to override the virtual environment.

Supply your own labelled volume and its `.7z.sha256` sidecar. The [archive specification](streaming/README.md#data-and-model) and `fixture()` in [streaming/tests.py](streaming/tests.py) describe the provenance, CSV parts and occurrence mask. Public tests work without a data preparation checkout.

```bash
bash training/wsl.sh train start --archive out/archives/lichess-d4-00001.7z --run-dir out/experiment-01
bash training/wsl.sh train verify --run-dir out/experiment-01
python training/halfkp_train.py quantize --input out/experiment-01/halfkp_model.txt --output out/experiment-01/halfkp_quant.txt
```

Keep the same `--run-dir` for `status`, `stop`, `resume` and `verify`. See the [workflow](streaming/README.md) for multi-volume runs and recovery.

## Where to make changes

- `streaming/__main__.py` defines run options. `streaming/run.py` coordinates audits, training, validation and checkpoints.
- `streaming/model.py` handles batches, loss and optimization. `halfkp_train.py` provides reference features, network operations, export and quantization.
- `streaming/source.py` and `tools/halfkp_preprocess_cpp/` read and encode positions. [DATA_CONTRACT.md](DATA_CONTRACT.md) covers the CSV audit and reference pilot.
- `.gitignore` lists approved files. Add new source or test paths there explicitly. Keep datasets, credentials, notebooks, reports, checkpoints and models local.
