from adk_agent.settings import Settings
from adk_agent.rag.loader import load_documents
from adk_agent.rag.chunker import chunk_documents
from adk_agent.rag.index import SimpleTfidfIndex
from adk_agent.rag.vector_index import EmbeddingIndex
from adk_agent.rag.embedder import embed_texts


def main() -> None:
    settings = Settings()
    docs = load_documents(settings.raw_dir, settings.include_answers_in_context)
    if not docs:
        print("No documents found in data/raw. Add materials and try again.")
        return

    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)

    tfidf = SimpleTfidfIndex()
    tfidf.build(chunks)
    tfidf.save(settings.index_path)
    print(f"TF-IDF indexed {len(chunks)} chunks -> {settings.index_path}")

    if settings.use_vector_retrieval:
        try:
            texts = [c.text for c in chunks]
            vectors = embed_texts(
                texts,
                task_type=settings.embed_task_doc,
                model=settings.embed_model,
                batch_size=settings.embed_batch_size,
            )
            vindex = EmbeddingIndex(chunks, vectors, settings.embed_model)
            vindex.save(settings.vector_index_path)
            print(f"Vector index saved -> {settings.vector_index_path}")
        except Exception as exc:
            print(f"Vector index skipped: {exc}")


if __name__ == "__main__":
    main()
