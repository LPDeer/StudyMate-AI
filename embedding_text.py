from sentence_transformers import SentenceTransformer
from sentence_transformers import util
model=SentenceTransformer('all-MiniLM-L6-v2')  
print("Embedding model loaded successfully!") 
sentences = [
    "A car is used for transportation.",
    "Automobiles help people travel.",
    "I love eating chocolate cake."
]

embeddings = model.encode(sentences)

print("Shape:", embeddings.shape)

print("Similarity 1:", util.cos_sim(embeddings[0], embeddings[1]))
print("Similarity 2:", util.cos_sim(embeddings[0], embeddings[2]))