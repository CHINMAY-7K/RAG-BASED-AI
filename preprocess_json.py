import requests
import os
import joblib
import json
import pandas as pd

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    
    embedding = r.json()["embeddings"] 
    return embedding

jsons = os.listdir("jsons")  # List all the jsons 
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    texts = [c['text'] for c in content['chunks']]

    print("Total chunks:", len(texts))
    print("Maximum text length:", max(len(t) for t in texts))

    embeddings = create_embedding(texts[:1])
       
    for i, chunk in enumerate(content['chunks'][:1]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 
    
# print(my_dicts)

df = pd.DataFrame.from_records(my_dicts)
print(df)

joblib.dump(df, "embeddings.joblib")

print("Embeddings saved successfully!")
# a = create_embedding(["Cat sat on the mat", "Harry dances on a mat"])
# print(a)