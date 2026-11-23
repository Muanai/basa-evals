"""RAG semantic retrieval benchmark execution harness."""

import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from basa_evals import __version__
from basa_evals.adapters.base import BasePreprocessor
from basa_evals.core.provenance import compute_file_sha256, get_git_commit
from basa_evals.core.schema import (
    CorpusDocument,
    RetrievalBenchmarkReport,
    RetrievalQuery,
    RetrievalTaskSummary,
    RunProvenance,
)
from basa_evals.metrics.retrieval import compute_retrieval_summary
from basa_evals.retrieval.base import RetrieverAdapter


class RetrievalRunner:
    """Execution runner evaluating text normalizers on RAG query-to-KB retrieval."""

    @classmethod
    def run_benchmark(
        cls,
        documents: list[CorpusDocument],
        queries: list[RetrievalQuery],
        systems: list[BasePreprocessor],
        retriever: RetrieverAdapter,
        suite_name: str = "default",
        top_k: int = 10,
        corpus_path: Path | None = None,
        queries_path: Path | None = None,
    ) -> RetrievalBenchmarkReport:
        """Index the formal KB once and benchmark query-side normalization across SUTs."""
        if not documents:
            raise ValueError("Cannot run retrieval benchmark with an empty corpus.")
        if not queries:
            raise ValueError("Cannot run retrieval benchmark with empty queries.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")

        doc_id_set = {doc.doc_id for doc in documents}
        for q in queries:
            for rel_id in q.relevant_doc_ids:
                if rel_id not in doc_id_set:
                    raise ValueError(
                        f"Query '{q.query_id}' references unknown relevant_doc_id '{rel_id}'."
                    )

        run_id = str(uuid.uuid4())
        timestamp = datetime.now(UTC).isoformat()
        provenance = RunProvenance(
            git_commit=get_git_commit(),
            basa_evals_version=__version__,
            python_version=platform.python_version(),
            platform_system=platform.system(),
            platform_machine=platform.machine(),
        )

        corpus_sha = compute_file_sha256(corpus_path) if corpus_path and corpus_path.is_file() else ""
        queries_sha = compute_file_sha256(queries_path) if queries_path and queries_path.is_file() else ""

        retriever.index(documents)

        query_ids = [q.query_id for q in queries]
        slice_names = [q.slice for q in queries]
        raw_queries = [q.raw_query for q in queries]
        relevant_doc_ids_list = [q.relevant_doc_ids for q in queries]

        raw_rankings = retriever.retrieve_batch(raw_queries, top_k=top_k)

        results: list[RetrievalTaskSummary] = []
        for system in systems:
            pred_queries = system.process_batch(raw_queries)
            norm_rankings = retriever.retrieve_batch(pred_queries, top_k=top_k)
            summary = compute_retrieval_summary(
                system_id=system.system_id,
                retriever_id=retriever.retriever_id,
                corpus_size=len(documents),
                top_k=top_k,
                query_ids=query_ids,
                slice_names=slice_names,
                raw_queries=raw_queries,
                pred_queries=pred_queries,
                relevant_doc_ids_list=relevant_doc_ids_list,
                raw_rankings=raw_rankings,
                norm_rankings=norm_rankings,
            )
            results.append(summary)

        return RetrievalBenchmarkReport(
            run_id=run_id,
            timestamp=timestamp,
            provenance=provenance,
            suite_name=suite_name,
            retriever_id=retriever.retriever_id,
            corpus_size=len(documents),
            query_count=len(queries),
            top_k=top_k,
            systems=[sys.system_id for sys in systems],
            corpus_sha256=corpus_sha,
            queries_sha256=queries_sha,
            results=results,
        )
