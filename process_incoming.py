import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding


def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:7b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "num_predict": 400
            }
        },
        timeout=300
    )

    r.raise_for_status()

    response = r.json()
    return response


df = joblib.load('embeddings.joblib')


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

# Find similarities of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx] 
# print(new_df[["title", "number", "text"]])


prompt = f"""
You are an expert teaching assistant for the
Sigma Web Development course.

Answer the user's question using ONLY the
provided video transcript context.

RULES:
1. Give a direct and clear answer.
2. Explain technical concepts in simple English.
3. Use the retrieved transcript as your source.
4. Never invent video numbers or timestamps.
5. Mention the video title and video number
   when the context supports them.
6. Give timestamps only when supported by
   the retrieved chunks.
7. If the context is insufficient, clearly say
   that you could not find the answer in the
   available course videos.
8. If the user says hello or greets you,
   respond with a short friendly greeting.
9. If the question is unrelated to the course,
   politely explain that you only answer
   Sigma Web Development course questions.
   
   TIMESTAMP INSTRUCTIONS:

1. Identify the relevant video chunks.
2. Report the actual start and end timestamps
   from the retrieved transcript.
3. Never invent or estimate timestamps.
4. If multiple consecutive chunks explain the
   same topic, provide their combined time range.
5. If the chunks are not consecutive, do not
   pretend they form one continuous time range.
6. Calculate duration from start and end.
7. If exact topic boundaries cannot be determined,
   clearly mention that.

RETRIEVED VIDEO CONTEXT:
{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

USER QUESTION:
{incoming_query}

Write a helpful, accurate and concise answer.
"""

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
