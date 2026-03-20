# Federated Learning for Privacy-Preserving Bias Mitigation in Healthcare AI

This project implements a federated learning prototype to study bias mitigation in privacy-sensitive healthcare AI settings.

## Features
- Federated learning simulation using Flower
- Local bias mitigation using AIF360 Reweighing
- Fairness evaluation using Equal Opportunity Difference (EOD)
- Non-IID client data partitions
- Baseline FL vs Fair-FL comparison

## Project Structure
- `main.py` — simulation orchestration and custom FedAvg logging
- `client.py` — Flower client logic and local mitigation
- `utils.py` — dataset loading, preprocessing, partitioning, fairness metrics
- `results/` — CSV results and generated plots

## Dataset
- Adult Census dataset used as a proxy dataset
- Sensitive attribute: `sex`
- Privileged group: Male
- Unprivileged group: Female

## Run
```bash
pip install -r requirements.txt
python main.py