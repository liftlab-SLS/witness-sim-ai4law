# Reproducing WitnessSim: environment notes

These notes add to the README. They record a pinned environment that installs cleanly, the steps in the order the code actually expects, what hardware each step needs, and mismatches found by reading and running the non-model parts of the code.

No Llama weights were downloaded and no Anthropic API calls were made while writing this. Anything that needs the 8B model, a GPU or the API is marked **UNVERIFIED**.

## 1. Environment

Python 3.11 and 3.12 both work. `requirements.in` lists the top-level packages, and `requirements.txt` is a universal lock made with uv 0.9.26:

```bash
uv venv -p 3.11 .venv          # or -p 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Key pins (both Pythons unless noted):

| package | version |
|---|---|
| torch | 2.15.0 |
| transformers | 5.25.1 |
| accelerate | 1.16.0 |
| bitsandbytes | 0.50.2 |
| anthropic | 2.17.0 |
| numpy | 2.4.6 (3.11) / 2.5.5 (3.12) |
| scipy | 1.17.1 (3.11) / 1.18.1 (3.12) |
| scikit-learn | 1.9.1 |
| pymupdf | 2.2 |

What was checked, on macOS arm64 only (Apple M1 Max, 64 GB, no CUDA):

- A clean install from `requirements.txt` succeeds on Python 3.11.14 and 3.12.1.
- All repo modules import, and the WitnessSim state loop (`state_engine.py` + `prompt_builder.py`) runs for 20 turns with values staying in [0, 1].
- `batch_sim.py --preview` works on a small synthetic question zip.
- `extract_activations.py` runs end to end on a tiny random Llama-architecture model built locally (not Llama-3.1-8B), after the one-line device fix in section 4, bug 1.

**UNVERIFIED:** a Linux/CUDA install from this lock. The lock resolves for Linux and pulls CUDA 13 wheels for torch. The required NVIDIA driver version was not checked.

Added versus the README `pip install` line: `accelerate` (required by `device_map="auto"`), `bitsandbytes` (4-bit loading in two notebooks), `pymupdf` (`--docs` with PDFs), `jupyter` and `ipywidgets`.

## 2. Hardware and access

| Step | Needs |
|---|---|
| 1–2 story generation | Anthropic API key. Default model `claude-opus-4-5`. |
| 3–5 vectors, 7–8 encoding | Llama-3.1-8B-Instruct (gated on Hugging Face, accept the licence first). bf16 needs about 16 GB of GPU memory for the weights alone. The notebooks load in 4-bit via bitsandbytes instead. **UNVERIFIED** on any GPU. |
| 6 WitnessSim | Anthropic API key. Hard-coded model `claude-sonnet-4-20250514`. **UNVERIFIED** whether that model id is still served. |
| 9 analysis | CPU is enough once caches exist, but its first cells also load Llama. |

Inputs you must supply: the UCSF opioid deposition transcripts and the attorney question zip (see section 3).

## 3. Steps in the order the code expects

1. `python generate_stories.py` produces `data/stories.jsonl`. This file is already in the repo.
2. `python generate_neutral_stories.py` produces `data/neutral_stories.jsonl`. **Note:** `denoise_vectors.ipynb` reads `data/neutral_depositions.jsonl` instead. That file is in the repo, but no script in the repo generates it.
3. `python extract_activations.py` (bf16) or `extract_activations.ipynb` (4-bit) produces `data/emotion_vectors.pt`. The notebook sets `CUDA_VISIBLE_DEVICES="1,2"`. Edit that line for your machine.
4. `denoise_vectors.ipynb` produces `data/emotion_vectors_denoised.pt`.
5. `validate_vectors.ipynb`.
6. WitnessSim. To match the paper's 10 archetypes, pass them explicitly, because the code defaults to 14:
   ```bash
   python batch_sim.py --questions-zip attorney_questions.zip \
     --witnesses "Catherine Jackson" "Hugh O'Neill" "Jane Williams" "Jeffrey Kilper" "John Adams" \
                 "Kirk Dumont" "Mark Pugh" "Michael Wessler" "Tiffany Kilper" "Todd Dean" \
     --archetypes Combative Cooperative Defensive Dogmatic Inventive Loquacious Nervous Neutral Overconfident Overprepared \
     --out output/
   ```
   Run `--preview` first to check that every witness has a question file. The output is `output/<witness_slug>/<archetype>_transcript.txt` and `<archetype>_deltas.json`. The README's `output/<witness>/<archetype>/transcript.txt` / `deltas.jsonl` layout is not what the code writes, but the analysis notebook globs the layout the code actually writes, so the steps still connect.
7. `encode_depositions.ipynb` reads real transcripts from `data/*.txt`, not `transcripts_txt/`. Name each transcript by its UCSF document id (for example `MNKOI0004568397.txt`), because `witness_sim_analysis.ipynb` maps witnesses to real depositions through those ids (`WITNESS_TO_DOCS`).
8–9. `witness_sim_analysis.ipynb`.

Before running either of the last two notebooks, add `from pathlib import Path; BASE_DIR = Path.cwd()` as the first line of its first code cell (bug 2).

## 4. Bugs and mismatches found

Found by reading the code and by running the parts that need no model.

1. **Device mismatch on Apple Silicon (and any non-CUDA accelerator).** `extract_activations.py` sets `device = "cuda" if available else "cpu"` but loads the model with `device_map="auto"`, which places it on MPS. Inputs then go to CPU and the run fails with `RuntimeError: Passed CPU tensor to MPS op`. Reproduced. Fix: `).to(model.device)` instead of `).to(device)` (line 73). After that change the script runs on a tiny random model.
2. **`BASE_DIR` used before it is defined.** The first code cell of `encode_depositions.ipynb` and of `witness_sim_analysis.ipynb` calls `sys.path.append(str(BASE_DIR))` before `from config import ... BASE_DIR`, which raises `NameError` in a fresh kernel. Reproduced by running that cell on its own.
3. **Missing modules.** `batch_sim.py --input-file` imports `persona_builder` and `document_processor`. Neither file is in the repo or in `witness-sim-eval-for-github.zip`, so document-first mode fails with `ModuleNotFoundError`. Reproduced.
4. **Archetype count.** The paper and README describe 10 archetypes (100 transcripts). `batch_sim.py` defaults to 14 (it adds Forgetful, Evasive, Pedantic and Charming). A misspelt `--archetypes` value is dropped silently and the run does nothing. Reproduced.
5. **Story counts.** The paper and README say 125 stories per emotion (2,875 in total). `data/stories.jsonl` has 3,850 lines (150–185 per emotion). `data/depositions.jsonl` has exactly 2,875 (125 per emotion). It is unclear which file produced the paper's vectors.
6. **Validation overlap.** `validate_vectors.ipynb` holds out the last 40 stories per emotion from `data/stories.jsonl`, but `extract_activations` builds the vectors from every story in the same file. The "held-out" stories are therefore also in the training set, which may inflate the reported mean rank. Found by reading; not run.
7. **bf16 vs 4-bit.** The `.py` extractor loads bf16 and the `.ipynb` extractor loads 4-bit NF4. The two give different activations, so results depend on which one you run.
8. **Analyses not found in the notebook.** The README lists a permutation test, timescale fitting with a Mann-Whitney U test, and a DeLong test. Text search of `witness_sim_analysis.ipynb` finds no code for any of them (there is `roc_auc_score`). They may live elsewhere. **UNVERIFIED.**
9. **Label mismatch.** `witness_sim_analysis.ipynb` labels P as "Pressure" and V as "Volatility". In `state_engine.py` they are Performance and Verbosity, so plot labels will be wrong.
10. **Small issues.**
    - `slugify` replaces the straight apostrophe twice and never the curly one, so `Hugh O’Neill` becomes `hugh_o_neill` and his question file is not found.
    - `encode_question` does not strip punctuation, so `monitoring?` does not match the topic word `monitoring`.
    - `--docs` PDF reading failures are caught and printed as warnings, so a missing `pymupdf` silently drops the documents.
    - transformers 5 warns that `torch_dtype` is deprecated (use `dtype`).
    - The README title ("Beyond the Facts") differs from the paper PDF ("Reading Between The Lines"). The paper's code link points to `liftlab-SLS/reading-between-the-lines`, which GitHub redirects to this repo.
    - The README "Data" section calls `batch_sim.py` Step 5; it is Step 6.
