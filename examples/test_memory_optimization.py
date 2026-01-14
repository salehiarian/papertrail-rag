#!/usr/bin/env python3
"""Demonstrate memory optimization: page_texts stripped from chunks.

Shows that after splitting:
- Parent document has page_texts in metadata (needed for computing pages)
- Child chunks have page_start/page_end but NOT page_texts (memory savings)
"""
from lit_assistant.ingest import Document, split_document

if __name__ == "__main__":
    # Create a document with simulated page_texts
    page_texts = [
        "This is page 1 with some content " * 100,  # ~3400 chars
        "This is page 2 with different text " * 100,
        "This is page 3 with more information " * 100,
    ]
    
    full_text = "\n\n".join(page_texts)
    
    doc = Document(
        id="test.pdf",
        path="/fake/test.pdf",
        metadata={
            "pages": len(page_texts),
            "page_texts": page_texts,  # Large data!
        },
        text=full_text,
    )
    
    print("=" * 70)
    print("BEFORE SPLITTING")
    print("=" * 70)
    print(f"Document ID: {doc.id}")
    print(f"Document text length: {len(doc.text):,} chars")
    print(f"Has page_texts in metadata: {'page_texts' in doc.metadata}")
    if 'page_texts' in doc.metadata:
        total_page_text_size = sum(len(p) for p in doc.metadata['page_texts'])
        print(f"Total page_texts size: {total_page_text_size:,} chars")
    
    # Split into chunks
    chunks = split_document(doc, chunk_size=2000, chunk_overlap=200)
    
    print("\n" + "=" * 70)
    print("AFTER SPLITTING")
    print("=" * 70)
    print(f"Number of chunks: {len(chunks)}")
    print(f"\nFirst chunk:")
    print(f"  ID: {chunks[0].id}")
    print(f"  Text length: {len(chunks[0].text):,} chars")
    print(f"  Has page_texts: {'page_texts' in chunks[0].metadata}")
    print(f"  Has page_start: {'page_start' in chunks[0].metadata}")
    print(f"  Has page_end: {'page_end' in chunks[0].metadata}")
    if 'page_start' in chunks[0].metadata:
        print(f"  Page range: {chunks[0].metadata['page_start']}-{chunks[0].metadata['page_end']}")
    
    # Calculate memory savings
    if 'page_texts' not in chunks[0].metadata:
        print(f"\n✅ Memory optimization working!")
        print(f"   Original page_texts size: {total_page_text_size:,} chars")
        print(f"   If NOT stripped, would duplicate across {len(chunks)} chunks")
        print(f"   Memory saved: ~{total_page_text_size * len(chunks):,} chars")
        print(f"   (page ranges computed and stored instead)")
    else:
        print(f"\n❌ page_texts still in chunk metadata (memory leak)")
