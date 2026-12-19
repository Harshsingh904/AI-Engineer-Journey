
import os
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

# 1. Locate and load the root .env file
env_path = Path(r"C:\Users\hardi\ai_engineer\.env")

print("Script location:", Path(__file__).resolve())
print("ENV location:", env_path)
print("ENV exists:", env_path.exists())

if not env_path.exists():
    raise FileNotFoundError(f".env file not found: {env_path}")

load_dotenv(dotenv_path=env_path, override=True)

# 2. Read credentials
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

print("\n--- Environment Check ---")
print("QDRANT URL:", repr(qdrant_url))
print("API key loaded:", bool(qdrant_api_key))

if not qdrant_url or not qdrant_api_key:
    raise ValueError("QDRANT_URL or QDRANT_API_KEY is missing!")

# 3. Initialize Qdrant client
print("\n--- Connecting to Qdrant ---")

client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key,
    timeout=30
)

# 4. Test connection
try:
    collections = client.get_collections()
    print("Connected to Qdrant successfully!")
    print("Existing collections:", collections)

except Exception as e:
    print("Qdrant connection failed!")
    print("Error:", repr(e))
    raise

# 5. Create Knowledge collection if it doesn't exist
collection_name = "Knowledge"
EMBEDDING_SIZE = 384

try:
    if client.collection_exists(collection_name):
        print(f"\nCollection '{collection_name}' already exists.")

    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=EMBEDDING_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print(f"\nCollection '{collection_name}' created successfully!")

except Exception as e:
    print("Collection operation failed!")
    print("Error:", repr(e))
    raise

# 6. Verify collection
print("\n--- Final Verification ---")
print(client.get_collection(collection_name))
print("\nQdrant setup completed!")
