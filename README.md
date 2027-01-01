# Sprint 5

py -m venv security_venv
source security_venv/bin/activate

pip install --upgrade pip

pip install beautifulsoup4 \
            sentence-transformers

pip install fastapi==0.141.1 httpx2==2.9.1 


## Data

wget 'https://code.s3.yandex.net/ai-engineer/Угрозы_AI-системам/support_service.py' -O support_service.py

wget 'https://code.s3.yandex.net/ai-engineer/Защита_AI-системы/security_lab.json' -O security_lab.json


## Log
wget 'https://code.s3.yandex.net/ai-engineer/Мониторинг_безопасности_в_продакшне/traffic_day.jsonl' -O traffic_day.jsonl

```python
import json

log = [json.loads(line) for line in open("traffic_day.jsonl", encoding="utf-8")]
print(len(log))     # 200
print(log[0]) 
```

## Reliability

pip install sentence-transformers==5.6.1 \
            qdrant-client==1.19.0 

wget "https://code.s3.yandex.net/ai-engineer/Как спроектировать отказоустойчивый AI-сервис/reliability_lab.py" -O reliability_lab.py
wget "https://code.s3.yandex.net/ai-engineer/Как спроектировать отказоустойчивый AI-сервис/kb_articles.json" -O kb_articles.json


## Chapter 2 - Evaluation

wget 'https://code.s3.yandex.net/ai-engineer/Системная_оценка_AI/eval_lab.py' -O eval_lab.py
wget 'https://code.s3.yandex.net/ai-engineer/Системная_оценка_AI/eval_dataset.json' -O eval_dataset.json


## Chapter 2_2
wget 'https://code.s3.yandex.net/ai-engineer/Диагностика/diag_lab.py' -O diag_lab.py
wget 'https://code.s3.yandex.net/ai-engineer/Диагностика/diag_dataset.json' -O diag_dataset.json


## Chapter 3_1

wget 'https://code.s3.yandex.net/ai-engineer/Анализ_узких_мест/perf_lab.py' -O perf_lab.py
wget 'https://code.s3.yandex.net/ai-engineer/Анализ_узких_мест/perf_dataset.json' -O perf_dataset.json
wget 'https://code.s3.yandex.net/ai-engineer/Анализ_узких_мест/docker-compose.yml' -O docker-compose.yml

curl http://localhost:3010/api/public/health

