# BERT Sentiment Analysis API

Flask REST API for four Hugging Face BERT-based text classification models:

- Toxicity classification
- Emotion detection
- Multilingual star-rating sentiment
- Financial news sentiment

Returns flat JSON with probabilities rounded to 2 decimals.

## Project Overview

This project is a lightweight inference API built with Flask, PyTorch, and Transformers. Models and tokenizers are loaded at startup as global variables.

### Available Models

- `unitary/toxic-bert`
- `finiteautomata/bertweet-base-emotion-analysis`
- `nlptown/bert-base-multilingual-uncased-sentiment`
- `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`

## Tech Stack

- Python
- Flask
- PyTorch
- Hugging Face Transformers

## Repository Structure

- `main.py`: API app and routes
- `setup.py`: cx_Freeze packaging config (not runtime-critical)
- `AGENTS.md`: project conventions

## Installation

### Prerequisites

- Python 3.9+
- Internet access on first run (model download)

### Install Dependencies

```bash
pip install flask transformers torch
```

Optional:

```bash
pip install -r requierments.txt
```

## Usage

### Request Format

```json
{
  "text": "your input text"
}
```

### Response Format

- Flat JSON object
- Float values rounded to 2 decimals
- Probabilities usually sum to ~1.0

## API Endpoints

Base URL: `http://localhost:5000`

### `POST /toxic_bert`

Toxicity classification (6 labels).

Example response:

```json
{
  "toxic": 0.91,
  "obscene": 0.05,
  "insult": 0.03,
  "identity_hate": 0.0,
  "threat": 0.0,
  "severe_toxic": 0.01
}
```

### `POST /emotion_bert`

Emotion classification using model labels.

### `POST /stars_bert`

Multilingual star-rating sentiment using model labels.

### `POST /financial_bert`

Financial sentiment classification using model labels.

### `GET /`

Basic API info.

## How to Run

```bash
python main.py
```

Runs on port `5000` by default.

## How to Test

### Health Check

```bash
curl http://localhost:5000/
```

### Test Any Model Endpoint

```bash
curl -X POST http://localhost:5000/toxic_bert \
  -H "Content-Type: application/json" \
  -d '{"text": "you are terrible"}'
```

Replace `/toxic_bert` with `/emotion_bert`, `/stars_bert`, or `/financial_bert` as needed.

## Coding Conventions (Project-Specific)

- Keep routes in the main runtime file unless asked to refactor
- Keep responses flat and rounded to 2 decimals
- Keep model/tokenizer globals loaded at startup
- Keep endpoint naming style `/<model_name>_bert`
- Do not change model IDs unless requested

## Notes and Limitations

- First startup may be slow (model loading/downloading)
- No auth, rate limiting, or persistence
- Minimal input validation by design

## Troubleshooting

- Slow startup: wait for first-time model download
- Import errors: verify `flask`, `transformers`, `torch` installation
- Port conflict: free port `5000` and restart
