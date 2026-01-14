#!/usr/bin/env python3
"""Demonstrate vector store persistence.

Shows that build_indices loads from disk if store exists,
avoiding expensive re-embedding on subsequent runs.
"""
import tempfile
import os
from lit_assistant.index import InMemoryVectorStore

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = os.path.join(tmpdir, "vector_store.jsonl")
        
        # Create sample vectors (simulating embeddings)
        docs = [
            ("doc_0", [0.8, 0.2, 0.0], "machine learning"),
            ("doc_1", [0.7, 0.3, 0.1], "deep learning"),
            ("doc_2", [0.1, 0.2, 0.9], "natural language"),
        ]
        
        print("=" * 70)
        print("RUN 1: Creating and saving vector store")
        print("=" * 70)
        store1 = InMemoryVectorStore()
        for doc_id, vec, text in docs:
            store1.add(doc_id, vec, metadata={"text": text}, text=text)
        
        print(f"✓ Created store with {len(store1.all_items())} items")
        store1.save(store_path)
        print(f"✓ Saved to {store_path}")
        
        # Test retrieval
        query_vec = [0.7, 0.2, 0.1]  # close to "machine learning"
        results1 = store1.search(query_vec, top_k=1)
        print(f"✓ Top result for query: {results1[0][0].metadata.get('text')}")
        
        print("\n" + "=" * 70)
        print("RUN 2: Loading from disk (NO re-embedding!)")
        print("=" * 70)
        store2 = InMemoryVectorStore.load(store_path)
        print(f"✓ Loaded {len(store2.all_items())} items from disk")
        print("  (On real data, this skips expensive sentence-transformers embedding)")
        
        # Same query should give same results
        results2 = store2.search(query_vec, top_k=1)
        print(f"✓ Top result for query: {results2[0][0].metadata.get('text')}")
        
        assert results1[0][0].id == results2[0][0].id, "Results should match"
        print("\n✅ Vector store successfully persisted and reused!")
        print(f"   File size: {os.path.getsize(store_path)} bytes")


