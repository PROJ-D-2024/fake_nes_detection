import json, glob, os
from elasticsearch import Elasticsearch, helpers

ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
INDEX = os.environ.get("ES_INDEX", "wiki")

def docs_from_extractor(path_glob):
    for p in glob.glob(path_glob, recursive=True):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    j = json.loads(line)
                    title = j.get("title","").strip()
                    text = j.get("text","").strip()
                    if title and text:
                        yield {"_index": INDEX, "_source": {"title": title, "text": text}}
                except Exception:
                    continue

def ensure_index(es: Elasticsearch):
    if es.indices.exists(index=INDEX):
        return
    es.indices.create(index=INDEX, mappings={
        "properties": {
            "title": {"type": "text"},
            "text":  {"type": "text"}
        }
    })

def main():
    es = Elasticsearch(ES_HOST)
    ensure_index(es)
    actions = docs_from_extractor("extracted/**/*.json")
    helpers.bulk(es, actions, chunk_size=500, request_timeout=120)

if __name__ == "__main__":
    main()
