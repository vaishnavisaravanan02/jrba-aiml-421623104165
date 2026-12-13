# Malligai Fibernet (MFN) — AI/ML Customer Churn & Support Ticket System

**Repository:** `jrba-aiml-421623104165`

## Project Overview
Malligai Fibernet (MFN) is a regional fibre broadband provider in Madurai serving homes and shops across urban and rural blocks. This project implements an end-to-end, laptop-friendly Python ML and NLP solution to:
1. Clean messy billing and customer records and uncover churn drivers through Exploratory Data Analysis (EDA).
2. Train and compare customer churn prediction models without data leakage, evaluate business cost trade-offs, and audit group fairness.
3. Automatically classify WhatsApp support complaints (in English and Tanglish) and escalate uncertain or non-ASCII/Tamil-script messages to human agents.
4. Debug legacy ML helper utilities using test-driven bug fixes, `pytest`, and GitHub Actions CI.

## Problem Statement & Objectives
* **Problem:** High customer churn causes recurring revenue loss (₹8,388/year per lost customer), manual sorting of support tickets delays customer care, and legacy ML helper code contains silent bugs and data leakage.
* **Objectives:**
  * Clean 621 raw customer rows into 600 validated records using 8 deterministic rules (`prep.py`).
  * Maximize churn recall safely (`logistic_balanced`) while preventing data leakage and auditing Rural vs. Urban fairness (`train.py`).
  * Classify 4 ticket categories (`billing`, `installation`, `no_connection`, `slow_speed`) with `needs_human` fallback when confidence `< 0.50` (`tickets.py`).
  * Fix all 6 bugs in `ml_utils.py`, maintain ≥15 passing `pytest` tests, and automate testing with GitHub Actions.

## Technologies Used
* Python 3.10–3.13 (tested with Python 3.12 on GitHub Actions)
* `pandas` — data loading, cleaning, and aggregation
* `scikit-learn` — pipelines, preprocessing, churn classifiers, TF-IDF, Multinomial Naive Bayes, metrics
* `matplotlib` — EDA bar chart visualizations
* `pytest` — automated unit and integration testing
* Git & GitHub Actions — version control and CI

## Project Folder Structure
```text
jrba-aiml-421623104165/
├── .github/
│   └── workflows/
│       └── tests.yml          # GitHub Actions CI workflow
├── data/
│   ├── customers.csv          # Raw 621-row customer dataset (unchanged)
│   └── tickets.csv            # Raw 240-row support ticket dataset (unchanged)
├── out/                       # Auto-generated outputs (git-ignored)
│   ├── customers_clean.csv
│   ├── eda.png
│   ├── eda_extra.png
│   └── metrics.json
├── tests/
│   └── test_ml.py             # Automated pytest suite (21 tests)
├── .gitignore
├── BUGS.md                    # Documentation of all 6 fixed bugs
├── MODEL_CARD.md              # Model details, metrics, fairness, and safe use
├── README.md
├── ml_utils.py                # Debugged ML helper functions
├── prep.py                    # Task 1: Cleaning and EDA
├── requirements.txt           # Project dependencies
├── tickets.py                 # Task 3: NLP support ticket classifier
└── train.py                   # Task 2: Churn models, CV, leakage & fairness
```

## Installation
Run all commands from the top folder of the repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## Application Commands

| Command | Purpose |
| --- | --- |
| `python prep.py` | Clean customer data and generate EDA |
| `python train.py` | Train and evaluate churn models |
| `python tickets.py "ticket text"` | Classify a support ticket |

## How to Run & Expected Outputs

### 1. Data Cleaning & EDA (`prep.py`)
```powershell
python prep.py
```
Expected console output:
```text
Raw rows: 621
Clean rows: 600
Churn rate: 26.3%
Missing avg_speed_mbps: 31
```
Generates `out/customers_clean.csv`, `out/eda.png`, and `out/eda_extra.png`.

### 2. Churn Prediction & Fairness (`train.py`)
```powershell
python train.py
```
Trains `baseline`, `logistic`, `logistic_balanced` (test accuracy `0.680`, precision `0.429`, recall `0.600`, F1 `0.500`, 5-fold train CV F1 `0.527 ± 0.055`), `tree`, and a labeled `leakage` experiment (`final_bill_raised`), prints the Rural/Urban fairness report, and saves all results to `out/metrics.json`.

### 3. Support Ticket Classifier (`tickets.py`)
```powershell
python tickets.py "Net not working since morning"
# Output: no_connection (1.00)

python tickets.py "hello"
# Output: needs_human (0.36) - send to a support agent

python tickets.py "இணையம் வேலை செய்யவில்லை"
# Output: needs_human (0.28) - send to a support agent
```
Running `python tickets.py` with no arguments prints `Usage: python tickets.py "<ticket text>"` to `stderr` and exits with code `1`.

## Running Tests & GitHub Actions
Run the full automated test suite locally:
```powershell
python -m pytest -v
```
All **21 tests** cover `prep.py`, `train.py`, `tickets.py`, and `ml_utils.py`. On every `push` or `pull_request`, [.github/workflows/tests.yml](.github/workflows/tests.yml) installs `requirements.txt` on `ubuntu-latest` with Python `3.12` and runs `python -m pytest -v`.
