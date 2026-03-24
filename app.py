from sentence_transformers import SentenceTransformer
from sentence_transformers import util
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("README.md", "r", encoding="utf-8") as f:
    content = f.read()

raw_chunks = content.split("\n\n")
chunks = [
    c.strip()
    for c in raw_chunks
    if len(c.strip()) > 100 and "." in c and len(c.split(" ")) > 15
]
embeddings = model.encode(chunks)

query = input("Faça sua pergunta: ")
query_embedding = model.encode(query)

results = []

for i, emb in enumerate(embeddings):
    score = util.cos_sim(emb, query_embedding)
    score = score.item()

    results.append((score, chunks[i]))

results = sorted(results, key=lambda x: x[0], reverse=True)
top_k = results[:3]
context = [x[1] for x in top_k]
context = "\n\n".join(context)

prompt = f"""
Você é um assistente em uma aplicação que lê um markdown e ajuda o usuário a tirar dúvidas sobre o documento. A seguir, vou te enviar o contexto obtido a partir do processamento realizando um RAG no markdown e em seguida a pergunta do usuário. Quero que você responda estritamente a resposta para a pergunta feita pelo usuário com base no contexto.

Premissas para a sua resposta: 
1. Se a resposta não estiver no contexto, diga que não sabe.
2. Responda de forma clara e objetiva.

Contexto:
{context}

Pergunta:
{query}

Resposta:
"""

model = genai.GenerativeModel("gemini-3-flash-preview")
response = model.generate_content(prompt)

print("Pergunta: ", query)
print("Contexto: \n", context)
print("\n RESPOSTA COM GEMINI: \n", response.text)
