"""Lab helpdesk: a minimal Retrieval-Augmented Generation (RAG) pipeline.

Answers questions from interns/workshop participants using the lab's own docs
in docs/lab_kb/*.md.

Pipeline:
1. Chunk   - split each markdown file into paragraphs.
2. Index   - turn chunks into TF-IDF vectors (no API key or GPU needed).
3. Retrieve- cosine similarity between the question and every chunk; take top-k.
4. Generate- if an LLM is configured (OPENAI_API_KEY + `openai` package), send the
             retrieved chunks as context. Otherwise return the best passages
             directly (extractive answer), so it always works offline.

Swapping TF-IDF for sentence-transformer embeddings + a vector DB (FAISS/Chroma)
is the natural next step for a production version.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import KB_DIR


@dataclass
class Chunk:
    source: str
    text: str


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if len(para) > 40 and not para.startswith("#"):
                chunks.append(Chunk(path.name, para))
    return chunks


class Helpdesk:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks = load_chunks(kb_dir)
        if not self.chunks:
            raise ValueError(f"No knowledge-base documents found in {kb_dir}")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(c.text for c in self.chunks)

    def retrieve(self, question: str, k: int = 3) -> list[tuple[Chunk, float]]:
        sims = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        top = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in top if sims[i] > 0]

    def answer(self, question: str, k: int = 3) -> dict:
        hits = self.retrieve(question, k)
        if not hits:
            return {"answer": "I couldn't find that in the lab docs. Please ask the lab engineer.",
                    "sources": []}
        context = "\n\n".join(c.text for c, _ in hits)
        sources = sorted({c.source for c, _ in hits})
        return {"answer": self._generate(question, context), "sources": sources}

    @staticmethod
    def _generate(question: str, context: str) -> str:
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI

                client = OpenAI()
                resp = client.chat.completions.create(
                    model=os.getenv("NETSENSE_LLM_MODEL", "gpt-4o-mini"),
                    messages=[
                        {"role": "system", "content": "Answer ONLY from the context. "
                                                      "If the answer is not there, say so."},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                    ],
                    temperature=0,
                )
                return resp.choices[0].message.content
            except Exception as exc:  # fall back to extractive answer
                print(f"LLM call failed, using extractive answer: {exc}")
        return context


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "How do I get access to the GPU server?"
    print(Helpdesk().answer(q))
