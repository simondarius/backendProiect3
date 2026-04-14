import flask
from flask import Flask,jsonify,request
from transformers import AutoTokenizer, AutoModelForSequenceClassification

TOXIC_BERT_TOKENIZER = AutoTokenizer.from_pretrained("unitary/toxic-bert")
TOXIC_BERT = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")

EMOTION_BERT_TOKENIZER= AutoTokenizer.from_pretrained("finiteautomata/bertweet-base-emotion-analysis")
EMOTION_BERT= AutoModelForSequenceClassification.from_pretrained("finiteautomata/bertweet-base-emotion-analysis")

STARS_BERT_TOKENIZER = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
STARS_BERT = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")

FINANCIAL_BERT_TOKENIZER = AutoTokenizer.from_pretrained("mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis")
FINANCIAL_BERT = AutoModelForSequenceClassification.from_pretrained("mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis")
app=Flask(__name__)

def get_model_response(tokenizer, model, text, prefix=None, label_map=None):
    encoded_text = tokenizer.encode(text, return_tensors='pt')
    result = (((model(encoded_text).logits.softmax(dim=1)) * 100).round() / 100)[0]
    if label_map is None:
        label_map = model.config.id2label

    response = {}
    for i in range(len(result)):
        label = label_map[i]
        key = f"{prefix}_{label}" if prefix else label
        response[key] = result[i].item()
    return response

@app.route("/toxic_bert",methods=['POST'])
def handle_toxicBert():
    toxic_label_map = {
        0: 'toxic',
        1: 'obscene',
        2: 'insult',
        3: 'identity_hate',
        4: 'threat',
        5: 'severe_toxic'
    }
    response = get_model_response(
        TOXIC_BERT_TOKENIZER,
        TOXIC_BERT,
        request.json.get('text'),
        label_map=toxic_label_map
    )
    return flask.jsonify(response)

@app.route("/emotion_bert",methods=['POST'])
def handle_emotionBert():
    response = get_model_response(
        EMOTION_BERT_TOKENIZER,
        EMOTION_BERT,
        request.json.get('text')
    )
    return jsonify(response)

@app.route("/stars_bert",methods=['POST'])
def handle_starsBert():
    response = get_model_response(
        STARS_BERT_TOKENIZER,
        STARS_BERT,
        request.json.get('text')
    )
    return jsonify(response)

@app.route("/financial_bert",methods=['POST'])
def handle_financialBert():
    response = get_model_response(
        FINANCIAL_BERT_TOKENIZER,
        FINANCIAL_BERT,
        request.json.get('text')
    )
    return jsonify(response)

@app.route("/all_bert",methods=['POST'])
def handle_allBert():
    text = request.json.get('text')
    toxic_label_map = {
        0: 'toxic',
        1: 'obscene',
        2: 'insult',
        3: 'identity_hate',
        4: 'threat',
        5: 'severe_toxic'
    }
    response = {}
    response.update(get_model_response(TOXIC_BERT_TOKENIZER, TOXIC_BERT, text, prefix='toxic', label_map=toxic_label_map))
    response.update(get_model_response(EMOTION_BERT_TOKENIZER, EMOTION_BERT, text, prefix='emotion'))
    response.update(get_model_response(STARS_BERT_TOKENIZER, STARS_BERT, text, prefix='stars'))
    response.update(get_model_response(FINANCIAL_BERT_TOKENIZER, FINANCIAL_BERT, text, prefix='financial'))
    return jsonify(response)

@app.route("/")
def handle_index():
    return jsonify({'name':'Model inference api','available_models':'none'})

app.run()
