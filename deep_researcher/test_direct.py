import sys
from pathlib import Path
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.research_agent import ResearchAgent

print("Initializing agent...")
agent = ResearchAgent(storage_path="./storage", enable_transformer=False)

print("Testing direct search...")
query = "cybersecurity threats"

# Get embedding
query_embedding = agent.embedding_generator.generate_query_embedding(query)
print(f"Query embedding shape: {query_embedding.shape}")

# Search directly
results = agent.vector_db.search(query_vector=query_embedding, k=3, threshold=0.0)
print(f"Found {len(results)} results")

for i, result in enumerate(results):
    print(f"\nResult {i+1}:")
    print(f"  Score: {result.similarity_score:.4f}")
    print(f"  File: {result.chunk.metadata.get('filename', 'Unknown')}")
    print(f"  Content: {result.chunk.content[:300]}...")