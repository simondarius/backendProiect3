# AGENTS.md — BERT Sentiment Analysis API

## Project Overview
Flask REST API serving four BERT-based NLP models for text analysis:
- `/toxic_bert` — toxicity classification (6 labels)
- `/emotion_bert` — emotion detection
- `/stars_bert` — star rating sentiment (multilingual)
- `/financial_bert` — financial news sentiment

Single file: `app.py`. Models are loaded at startup from HuggingFace.

## Stack
- Python, Flask, PyTorch, HuggingFace Transformers
- No database, no auth — pure inference API
- `setup.py` is cx_Freeze config for packaging, not relevant to runtime

## Coding Conventions
- Keep all routes in `app.py` unless explicitly told to refactor
- Response format is always flat JSON with float values rounded to 2 decimal places
- Model + tokenizer pairs are always loaded as module-level globals at startup
- Route naming convention: `/<model_name>_bert`, handler: `handle_<modelName>Bert`
- Do not add input validation unless asked — keep it minimal
- Do not change model names or HuggingFace model IDs

## How to Run
```bash
pip install flask transformers torch
python app.py
```
The server starts on port 5000 by default.

## How to Test a Route
```bash
curl -X POST http://localhost:5000/toxic_bert \
  -H "Content-Type: application/json" \
  -d '{"text": "you are terrible"}'
```
Expected: JSON object with float values for each label summing to ~1.0

## What NOT to Do
- Do not restructure into packages/modules unless explicitly asked
- Do not add a requirements.txt unless asked
- Do not modify setup.py — it is not part of the runtime
- Do not change the Flask app.run() call