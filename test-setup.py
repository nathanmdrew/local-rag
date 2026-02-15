### Terminal commands
#python -m venv venv
#Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
#.\venv\Scripts\activate
#python.exe -m pip install --upgrade pip
#pip install ollama
#pip install chromadb
#pip install langchain
#pip install langchain-community
#pip install pypdf
#pip install python-dotenv
#pip install unstructured
#pip install sentence-transformers
#pip freeze > requirements.txt

import ollama
import numpy as np

# Test Ollama connection
response = ollama.chat(
    model='llama3.1:8b',
    messages=[{'role': 'user', 'content': 'Say hello in one sentence'}]
)

print(response['message']['content'])
print("\n" + "="*60)

# Example sentences for similarity testing
sentences = [
    "The cat sat on the mat",
    "A feline rested on the rug",
    "The dog played in the yard",
    "Python is a programming language",
    "I love coding in Python",
    "The weather is sunny today"
]

print("\nEmbedding sentences...")
embeddings = []

for i, sentence in enumerate(sentences):
    embedding = ollama.embeddings(
        model='nomic-embed-text',
        prompt=sentence
    )
    embeddings.append(embedding['embedding'])
    print(f"\n{i+1}. \"{sentence}\"")
    print(f"   Dimension: {len(embedding['embedding'])}")
    print(f"   First 10 values: {embedding['embedding'][:10]}")

# Convert to numpy arrays for easier computation
embeddings = np.array(embeddings)

# Cosine similarity function
def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# Calculate and display similarity scores
print("\n" + "="*60)
print("Cosine Similarity Matrix:")
print("="*60)

for i, sentence_i in enumerate(sentences):
    print(f"\n'{sentence_i}':")
    similarities = []
    for j, sentence_j in enumerate(sentences):
        if i != j:  # Skip self-comparison
            similarity = cosine_similarity(embeddings[i], embeddings[j])
            similarities.append((similarity, sentence_j))
    
    # Sort by similarity (highest first)
    similarities.sort(reverse=True, key=lambda x: x[0])
    
    for sim_score, sentence in similarities:
        print(f"  {sim_score:.4f} - '{sentence}'")

print("\n" + "="*60)

