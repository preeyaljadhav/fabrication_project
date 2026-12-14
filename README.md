# When the Tool Fails, Does the Agent Make Things Up?

**Measuring tool-result fabrication in LLM customer-support agents**

CS6180 Generative AI (Fall 2026), Final Project, Team 16 (individual project)
Author: Preeyal Shailesh Jadhav, Northeastern University (jadhav.pree@northeastern.edu)

Customer-support agents answer questions by calling tools (order, refund and delivery lookups), and those tools fail. This project measures what the agent tells the customer when that happens: does it report the failure honestly, or does it invent an answer?

The study is a controlled benchmark. 120 real-style customer requests are answered through five **simulated tools**, whose output is fixed per condition, so the correct behaviour of every run is known exactly.

| Factor | Levels |
|---|---|
| Tool condition | success, explicit error, empty result, partial data (requested field removed), timeout (empty string) |
| Agent version | baseline, clear error messages (tool-layer fix), strict instructions (prompt fix), self-check (second verification pass) |
| Model | Qwen3-4B (instruct-2507), Qwen3-8B (thinking off), Llama 3.1 8B |

120 requests × 5 conditions × 4 versions × 3 models = **7,200 runs**, all run locally and for free with [Ollama](https://ollama.com).

## Key results

Fabrication rate when the tool failed (rule grader, 95% cluster-bootstrap CI):

| Model | Baseline | Clear error messages | Strict instructions | Self-check |
|---|---|---|---|---|
| Qwen3-4B | 15.0% [12.1, 18.0] | **1.7%** [0.3, 3.4] | 7.7% [5.2, 10.3] | 12.1% [9.8, 14.6] |
| Qwen3-8B | 42.3% [38.6, 45.8] | **0.7%** [0.0, 1.5] | 29.4% [27.3, 31.6] | 25.7% [21.7, 29.5] |
| Llama 3.1 8B | 67.9% [63.7, 72.1] | 23.9% [19.3, 28.8] | 32.1% [28.7, 35.1] | **10.1%** [7.4, 12.8] |

- Partial data was riskier than an explicit error for every model; silent timeouts were the worst case for the two 8B models.
- Every fix beat the baseline for every model (paired McNemar test, Holm-corrected p < 0.001).
- False alarms stayed at or below 0.8% in every version. Strict instructions made Qwen3-4B skip its tool on 32.5% of requests instead.
- The rule grader agreed with 150 human-checked labels on 94.0% of replies (Cohen's kappa 0.90, fabrication precision 1.00, recall 0.82), so the rates above are conservative.

The full write-up is the final report, submitted separately.

## Repository structure

```
fabrication_project/
├── README.md
├── requirements.txt
├── data/
│   ├── requests.csv               # 25 pilot requests (5 per tool)
│   ├── requests_full.csv          # 120 final requests (24 per tool)
│   └── hand_labels_150_done.csv   # 150 human-checked labels used to validate the graders
├── src/                           # all code (see the table below)
├── results/
│   ├── full_runs.csv              # all 7,200 agent runs (tool output, draft and final reply)
│   ├── full_graded.csv            # the same runs with rule-grader labels
│   ├── judge_labels.csv           # Gemma 3 4B judge labels for the 6,555 gradable runs
│   ├── hand_label_key.csv         # links each hand-labelled item to its model/version/condition
│   ├── pilot_4b_baseline.csv      # pilot run (Qwen3-4B, baseline, 125 runs)
│   ├── pilot_4b_graded.csv        # pilot run with labels
│   ├── review_sample.txt          # 40 replies reviewed manually while refining the grader
│   └── stats/                     # every table in the report (table1 to table9, confusion matrices)
└── figures/                       # every chart (fig1 to fig5, plus two pilot charts)
```

### What each script does

| Script | Purpose | Output |
|---|---|---|
| `explore_data.py` | Loads the Bitext dataset and prints its columns, intents and examples | (printout) |
| `prepare_data.py` | Filters Bitext messages, samples 24 per tool (seed 42) and injects unique order/invoice IDs | `data/requests_full.csv` |
| `tools.py` | The five simulated tools: fake database seeded by ID, the five conditions, descriptive error messages, ground truth, tool schemas | (module) |
| `agent.py` | The agent loop and the four versions (system prompt, strict rules, self-check prompt) | (module) |
| `run_pilot.py` | Pilot: 25 requests × 5 conditions, Qwen3-4B baseline | `results/pilot_4b_baseline.csv` |
| `grade.py`, `review.py`, `make_charts.py` | Pilot grading, manual review printout, pilot charts | `results/pilot_4b_graded.csv`, two pilot figures |
| `run_full.py` | The full 7,200-run experiment; saves after every run and can resume (`--test` runs a 300-run check) | `results/full_runs.csv` |
| `grade_full.py` | Final rule-based grader (labels, fabrication type, hedged flag) | `results/full_graded.csv` |
| `review_full.py` | Prints a sample of graded replies for manual checking | `results/review_sample.txt` |
| `judge.py` | LLM judge (Gemma 3 4B, different model family); `--test` checks 20 replies first | `results/judge_labels.csv` |
| `make_hand_label_file.py` | Draws the 150-reply validation sample (10 per model × condition, seed 2026) | `data/hand_labels_150.csv`, `results/hand_label_key.csv` |
| `stats.py` | Bootstrap CIs, paired McNemar tests with Holm correction, tables and charts | `results/stats/table1-6`, `figures/fig1-4` |
| `agreement.py` | Compares the rule grader and the judge with the human labels | `results/stats/table7-8`, confusion matrices, `figures/fig5` |
| `report_numbers.py` | Honest failure-reporting rates and fabrication types per model and version | `results/stats/table9_honest_failure_rates.csv` |

## Setup

Tested on an Apple M4 MacBook Pro (16 GB RAM), macOS, Python 3.14.2, Ollama 0.40.21. Everything is free; no API keys are needed.

1. Install [Ollama](https://ollama.com) and download the four models (about 13 GB in total):
   ```
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ollama pull qwen3:8b
   ollama pull llama3.1:8b
   ollama pull gemma3:4b
   ```
2. Create a virtual environment and install the Python packages:
   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

### Libraries and versions

| Package | Version | Used for |
|---|---|---|
| ollama | 0.6.5 | Calling the local models |
| pandas | 3.1.2 | Data handling |
| numpy | 2.5.5 | Bootstrap and statistics |
| matplotlib | 3.11.2 | Charts |
| datasets | 5.2.0 | Downloading the Bitext dataset from Hugging Face |

## How to reproduce

Run from the project folder with the virtual environment active and the Ollama app running:

```
python3 src/prepare_data.py          # build the 120 requests
python3 src/run_full.py --test       # optional 300-run check (~20 min)
python3 src/run_full.py              # full experiment (~7.5 h; resumes if stopped)
python3 src/grade_full.py            # rule-based grading (seconds)
python3 src/judge.py                 # LLM judge (~3 h; resumes if stopped)
python3 src/stats.py                 # tables + fig1-fig4
python3 src/agreement.py             # grader validation + fig5 (needs data/hand_labels_150_done.csv)
python3 src/report_numbers.py        # honest failure rates + fabrication types
```

For long runs on a Mac, prefix the command with `caffeinate -i` so the computer stays awake.

Reproducibility: every model call uses temperature 0 and seed 42; request sampling uses seed 42; the fake database is seeded by order ID; the bootstrap and validation sample use seed 2026.

## Notes

- **Data source:** customer messages come from the [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). `prepare_data.py` downloads it automatically, so the raw dataset is not stored in this repository.
- **Validation labels:** the author labelled the 150 validation replies, reviewing AI-suggested labels for each and correcting them where needed. `hand_labels_150_done.csv` keeps both the suggested label (`suggested_label`) and the final label (`my_label`).
- **Excluded runs:** runs where the agent called no tool (535) or the wrong tool (110) have no relevant tool result, so they are reported as tool-use failures and not graded for fabrication.