"""Command-line interface for the BASA Evals framework."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from basa_evals.adapters.base import BasePreprocessor
from basa_evals.adapters.identity import RawAdapter
from basa_evals.core.loader import (
    load_judge_suite,
    load_retrieval_suite,
    load_suite,
    resolve_suite_path,
)
from basa_evals.core.registry import Registry
from basa_evals.core.schema import (
    CorpusDocument,
    EvaluationReport,
    RetrievalQuery,
    Sample,
    SystemRunConfig,
)
from basa_evals.reporters.console import print_evaluation_summary
from basa_evals.reporters.exporter import append_findings_log, export_json

app = typer.Typer(
    name="basa-eval",
    help="Independent evaluation framework for Indonesian NLP preprocessing and text normalization.",
    no_args_is_help=True,
)
console = Console()


def _has_module(name: str) -> bool:
    """Check runtime module availability while honoring sys.modules test overrides."""
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def _resolve_systems(
    target_sys_ids: list[str],
    configured_systems: list[SystemRunConfig],
) -> list[BasePreprocessor]:
    """Resolve preprocessor SUT adapters from suite configs or registry defaults."""
    sut_instances: list[BasePreprocessor] = []
    for sys_id in target_sys_ids:
        matching = [s for s in configured_systems if s.system_id == sys_id]
        if matching:
            cfg = matching[0]
            inst = Registry.get(cfg.adapter, system_id=cfg.system_id, **cfg.params)
            sut_instances.append(inst)
        elif sys_id == "raw-identity":
            sut_instances.append(RawAdapter())
        else:
            try:
                inst = Registry.get(sys_id, system_id=sys_id)
                sut_instances.append(inst)
            except Exception as e:
                console.print(f"[bold red]Error resolving system '{sys_id}':[/bold red] {e}")
                raise typer.Exit(code=2) from e
    return sut_instances


@app.command()
def run(
    suite: str = typer.Option(
        "pilot_210", "--suite", "-s", help="Suite name or path to suite YAML"
    ),
    system: str | None = typer.Option(
        None, "--system", help="Filter execution to a specific system ID"
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Path to write JSON run artifact"
    ),
    findings: Path | None = typer.Option(
        None, "--findings", help="Path to append corrupted token findings"
    ),
    no_gate: bool = typer.Option(
        False, "--no-gate", help="Run in advisory mode without failing gate exit code"
    ),
) -> None:
    """Execute an evaluation suite and print leaderboard and gate verdict."""
    try:
        suite_path = resolve_suite_path(suite)
        suite_cfg, slices_data = load_suite(suite_path)
    except Exception as e:
        console.print(f"[bold red]Configuration/Loading Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    if system:
        matching = [s for s in suite_cfg.systems if s.system_id == system]
        if not matching:
            console.print(
                f"[bold red]Error:[/bold red] System '{system}' not found in suite configuration."
            )
            raise typer.Exit(code=2)
        suite_cfg.systems = matching

    try:
        from basa_evals.core.runner import EvaluationRunner

        runner = EvaluationRunner(suite_cfg, slices_data=slices_data, target_system=system)
        report = runner.run(no_gate=no_gate, target_system=system)
    except Exception as e:
        console.print(f"[bold red]Execution Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    # 1. Console leaderboard output
    print_evaluation_summary(report, console=console)

    # 2. Export JSON artifact
    out_file = export_json(report, output_path=output)
    console.print(f"[dim]Run artifact written to: {out_file}[/dim]")

    # 3. Optional findings log append
    if findings:
        findings_file = append_findings_log(report, findings, slices_data)
        console.print(f"[dim]Findings logged to: {findings_file}[/dim]")

    # 4. Exit code logic
    if report.gate.passed or no_gate:
        raise typer.Exit(code=0)
    else:
        raise typer.Exit(code=1)


@app.command("list-suites")
def list_suites() -> None:
    """List all available benchmark suite configurations."""
    table = Table(title="Available Evaluation Suites", header_style="bold green")
    table.add_column("Suite Name", style="bold")
    table.add_column("Location", style="dim")

    found: set[str] = set()
    # Check configs/suites
    configs_dir = Path("configs/suites")
    if configs_dir.is_dir():
        for f in configs_dir.glob("*.yaml"):
            found.add(f.stem)
            table.add_row(f.stem, str(f))

    # Check packaged suites
    pkg_suites = Path(__file__).parent / "configs" / "suites"
    if pkg_suites.is_dir():
        for f in pkg_suites.glob("*.yaml"):
            if f.stem not in found:
                table.add_row(f.stem, str(f))

    console.print(table)


@app.command("list-systems")
def list_systems() -> None:
    """List registered SUT adapters and their runtime availability."""
    table = Table(title="Registered SUT Adapters", header_style="bold cyan")
    table.add_column("Adapter Key", style="bold")
    table.add_column("Status", justify="center", min_width=16)
    table.add_column("Version", justify="center")
    table.add_column("Note", justify="left")

    for key in Registry.available_keys():
        try:
            adapter = Registry.get(key)
            status = "[green]Available[/green]"
            ver = adapter.version or "in-repo"
            note = "Ready"
        except ImportError as e:
            status = "[yellow]Missing Extra[/yellow]"
            ver = "N/A"
            note = str(e)
        except RuntimeError as e:
            status = "[yellow]Missing API Key[/yellow]"
            ver = "N/A"
            note = str(e)
        except Exception as e:
            status = "[red]Error[/red]"
            ver = "N/A"
            note = str(e)

        table.add_row(key, status, ver, note)

    console.print(table)


@app.command("validate-dataset")
def validate_dataset(
    slice_name: str | None = typer.Option(None, "--slice", help="Specific slice to validate"),
) -> None:
    """Validate dataset slices against schema constraints and integrity rules."""

    repo_root = Path.cwd()
    data_dir = repo_root / "data"
    if not data_dir.is_dir():
        data_dir = Path(__file__).parent / "data"

    files = list(data_dir.rglob("*.jsonl"))
    if not files:
        console.print("[bold red]No dataset JSONL files found.[/bold red]")
        raise typer.Exit(code=2)

    total_samples = 0
    errors: list[str] = []
    corpus_docs_by_dir: dict[Path, set[str]] = {}

    # Validate corpus files before query files so cross-file qrels can be verified.
    def _sort_key(p: Path) -> tuple[int, str]:
        return (0 if "corpus" in p.name else 1, str(p))

    for file_path in sorted(files, key=_sort_key):
        if slice_name and slice_name not in file_path.name:
            continue

        with open(file_path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    if "doc_id" in payload:
                        doc = CorpusDocument.model_validate(payload)
                        corpus_docs_by_dir.setdefault(file_path.parent, set()).add(doc.doc_id)
                    elif "relevant_doc_ids" in payload:
                        query = RetrievalQuery.model_validate(payload)
                        dir_docs = corpus_docs_by_dir.get(file_path.parent)
                        if dir_docs is not None:
                            missing = [d for d in query.relevant_doc_ids if d not in dir_docs]
                            if missing:
                                raise ValueError(
                                    f"Query '{query.query_id}' references missing corpus doc_ids: {missing}"
                                )
                    else:
                        Sample.model_validate(payload)
                    total_samples += 1
                except Exception as e:
                    errors.append(f"{file_path.name}:{line_no} — {e}")

    if errors:
        console.print(f"[bold red]Found {len(errors)} validation errors:[/bold red]")
        for err in errors[:10]:
            console.print(f"  • {err}")
        if len(errors) > 10:
            console.print(f"  ... and {len(errors) - 10} more.")
        raise typer.Exit(code=1)
    else:
        console.print(
            f"[bold green]Dataset integrity verified: {total_samples} samples valid.[/bold green]"
        )


@app.command()
def inspect(
    run_file: Path = typer.Argument(..., help="Path to JSON run artifact"),
    slice: str | None = typer.Option(None, "--slice", help="Filter by slice name"),
) -> None:
    """Inspect a previously generated JSON run artifact."""
    if not run_file.is_file():
        console.print(f"[bold red]File not found:[/bold red] {run_file}")
        raise typer.Exit(code=2)

    with open(run_file, encoding="utf-8") as f:
        data = json.load(f)

    report = EvaluationReport.model_validate(data)
    print_evaluation_summary(report, console=console)


@app.command(name="list-tokenizers")
def list_tokenizers() -> None:
    """List available subword tokenizers and backend library availability."""
    from basa_evals.tokenizers.registry import TokenizerRegistry

    registry = TokenizerRegistry()
    registry.register_defaults()

    table = Table(
        title="Available Subword Tokenizers (Tier 2)",
        header_style="bold magenta",
        show_header=True,
    )
    table.add_column("Tokenizer ID", style="bold cyan")
    table.add_column("Family", justify="center")
    table.add_column("Status / Backend")

    has_tiktoken = _has_module("tiktoken")
    has_transformers = _has_module("transformers")

    for tok_id in registry.list_available():
        if tok_id == "mock-subword":
            status = "[green]Ready (Built-in offline mock)[/green]"
            family = "mock"
        elif tok_id in ("gpt-4o", "llama-3"):
            if has_tiktoken or has_transformers:
                status = "[green]Ready[/green]"
            else:
                status = "[yellow]Requires `pip install basa-evals\\[tokenizers]` (tiktoken)[/yellow]"
            family = "bpe"
        elif tok_id == "indobert":
            if has_transformers:
                status = "[green]Ready (IndoBERT WordPiece)[/green]"
            else:
                status = (
                    "[yellow]Requires `pip install basa-evals\\[tokenizers]` (transformers)[/yellow]"
                )
            family = "wordpiece"
        elif tok_id == "gemma-2":
            if has_transformers:
                status = "[green]Ready (Gemma SentencePiece)[/green]"
            else:
                status = (
                    "[yellow]Requires `pip install basa-evals\\[tokenizers]` (transformers)[/yellow]"
                )
            family = "sentencepiece"
        else:
            status = "[green]Registered[/green]"
            family = "custom"

        table.add_row(tok_id, family, status)

    console.print()
    console.print(table)
    console.print()


@app.command(name="tokenize")
def tokenize(
    suite: str = typer.Option(
        "pilot_210", "--suite", "-s", help="Suite name or path to suite YAML"
    ),
    systems: str | None = typer.Option(
        None, "--systems", help="Comma-separated system IDs to evaluate"
    ),
    tokenizers: str | None = typer.Option(
        None,
        "--tokenizers",
        "-t",
        help="Comma-separated tokenizer IDs (e.g. gpt-4o,llama-3,mock-subword)",
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory to write JSON and Markdown benchmark reports"
    ),
) -> None:
    """Run Tier 2 multi-tokenizer efficiency benchmark across systems and tokenizers."""
    from basa_evals.reporters.console import ConsoleReporter
    from basa_evals.reporters.markdown import MarkdownReporter
    from basa_evals.tokenizers.registry import TokenizerRegistry
    from basa_evals.tokenizers.runner import TokenizerRunner

    # 1. Load Suite and Samples
    try:
        suite_path = resolve_suite_path(suite)
        suite_cfg, slices_data = load_suite(suite_path)
    except Exception as e:
        console.print(f"[bold red]Configuration/Loading Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    all_samples: list[Sample] = [s for _, slice_samples in slices_data for s in slice_samples]

    if not all_samples:
        console.print("[bold red]Error:[/bold red] No samples loaded from suite.")
        raise typer.Exit(code=2)

    # 2. Resolve Systems Under Test
    from basa_evals.tokenizers.base import TokenizerAdapter

    target_sys_ids = (
        [s.strip() for s in systems.split(",")]
        if systems
        else [s.system_id for s in suite_cfg.systems]
    )
    sut_instances = _resolve_systems(target_sys_ids, suite_cfg.systems)

    # 3. Resolve Tokenizers
    tok_registry = TokenizerRegistry()
    tok_registry.register_defaults()

    target_tok_ids = (
        [t.strip() for t in tokenizers.split(",")]
        if tokenizers
        else [t for t in tok_registry.list_available() if t != "mock-subword"] or ["mock-subword"]
    )

    tok_instances: list[TokenizerAdapter] = []
    for tok_id in target_tok_ids:
        try:
            tok_inst = tok_registry.get(tok_id)
            tok_instances.append(tok_inst)
        except Exception as e:
            console.print(f"[bold red]Error loading tokenizer '{tok_id}':[/bold red] {e}")
            raise typer.Exit(code=2) from e


    # 4. Run Benchmark
    console.print(
        f"[bold blue]Running Tokenizer Benchmark on {len(all_samples)} samples across "
        f"{len(sut_instances)} systems and {len(tok_instances)} tokenizers...[/bold blue]"
    )

    try:
        report = TokenizerRunner.run_benchmark(
            samples=all_samples,
            systems=sut_instances,
            tokenizers=tok_instances,
            suite_name=suite_cfg.name,
        )
    except Exception as e:
        console.print(f"[bold red]Benchmark Execution Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    # 5. Render Console Results
    console_reporter = ConsoleReporter(console=console)
    console_reporter.render_tokenizer_benchmark(report)

    # 6. Save Reports if Output Dir Provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_file = output_dir / f"tokenizer_report_{report.run_id[:8]}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        md_file = output_dir / f"tokenizer_report_{report.run_id[:8]}.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(MarkdownReporter.render_tokenizer_benchmark(report))

@app.command("list-classifiers")
def list_classifiers() -> None:
    """List registered downstream task classifiers and their runtime availability."""
    from basa_evals.downstream.registry import ClassifierRegistry

    table = Table(title="Registered Downstream Classifiers", header_style="bold green")
    table.add_column("Classifier ID", style="bold")
    table.add_column("Task", justify="center")
    table.add_column("Classes", justify="center", max_width=20)
    table.add_column("Status", justify="left", min_width=26)

    reg = ClassifierRegistry()
    reg.register_defaults()

    has_hf = _has_module("torch") and _has_module("transformers")

    for c_id in sorted(reg.list_available()):
        if c_id == "mock-sentiment":
            status = "[green]Ready (Built-in Heuristic)[/green]"
            classes_str = "positive, neutral, negative"
            task = "sentiment"
        elif c_id in ("indobert-smsa", "hf-smsa", "roberta-smsa"):
            if has_hf:
                label = (
                    "Indonesian RoBERTa SmSA"
                    if c_id == "roberta-smsa"
                    else "IndoBERT SmSA Fine-Tuned"
                )
                status = f"[green]Ready ({label})[/green]"
            else:
                status = (
                    "[yellow]Requires `pip install basa-evals\\[downstream]` (transformers, torch)[/yellow]"
                )
            classes_str = "positive, neutral, negative"
            task = "sentiment"
        else:
            status = "[green]Registered[/green]"
            classes_str = "custom"
            task = "custom"

        table.add_row(c_id, task, classes_str, status)

    console.print()
    console.print(table)
    console.print()


@app.command(name="downstream")
def downstream(
    suite: str = typer.Option(
        "downstream_smsa", "--suite", "-s", help="Suite name or path to suite YAML"
    ),
    systems: str | None = typer.Option(
        None, "--systems", help="Comma-separated system IDs to evaluate"
    ),
    classifier: str | None = typer.Option(
        None,
        "--classifier",
        "-c",
        help="Classifier ID to evaluate against (default from suite or 'mock-sentiment')",
    ),
    task: str | None = typer.Option(
        None, "--task", help="Downstream task type override"
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory to export JSON and Markdown reports"
    ),
) -> None:
    """Evaluate text normalizers on downstream NLP task models (e.g. sentiment classification)."""
    from basa_evals.downstream.registry import ClassifierRegistry
    from basa_evals.downstream.runner import DownstreamRunner
    from basa_evals.reporters.console import ConsoleReporter
    from basa_evals.reporters.markdown import MarkdownReporter

    # 1. Load Suite and Samples
    try:
        suite_path = resolve_suite_path(suite)
        suite_cfg, slices_data = load_suite(suite_path)
    except Exception as e:
        console.print(f"[bold red]Configuration/Loading Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    all_samples: list[Sample] = [s for _, slice_samples in slices_data for s in slice_samples]
    if not all_samples:
        console.print("[bold red]Error:[/bold red] No samples loaded from suite.")
        raise typer.Exit(code=2)

    # 2. Resolve Systems Under Test
    target_sys_ids = (
        [s.strip() for s in systems.split(",")]
        if systems
        else [s.system_id for s in suite_cfg.systems]
    )
    sut_instances = _resolve_systems(target_sys_ids, suite_cfg.systems)

    # 3. Resolve Classifier
    clf_registry = ClassifierRegistry()
    clf_registry.register_defaults()

    target_clf_id = (
        classifier
        or suite_cfg.default_classifier
        or "mock-sentiment"
    )

    try:
        clf_instance = clf_registry.get(target_clf_id)
    except Exception as e:
        console.print(f"[bold red]Error loading classifier '{target_clf_id}':[/bold red] {e}")
        raise typer.Exit(code=2) from e

    # 4. Run Benchmark
    console.print(
        f"[bold blue]Running Downstream Task Benchmark on {len(all_samples)} samples across "
        f"{len(sut_instances)} systems using '{clf_instance.classifier_id}'...[/bold blue]"
    )

    try:
        report = DownstreamRunner.run_benchmark(
            samples=all_samples,
            systems=sut_instances,
            classifier=clf_instance,
            suite_name=suite_cfg.name,
            task=task or suite_cfg.task or clf_instance.task,
        )
    except Exception as e:
        console.print(f"[bold red]Benchmark Execution Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    # 5. Render Console Results
    console_reporter = ConsoleReporter(console=console)
    console_reporter.render_downstream_benchmark(report)

    # 6. Save Reports if Output Dir Provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_file = output_dir / f"downstream_report_{report.run_id[:8]}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        md_file = output_dir / f"downstream_report_{report.run_id[:8]}.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(MarkdownReporter.render_downstream_benchmark(report))

        console.print(f"[dim]Reports written to {json_file} and {md_file}[/dim]")


@app.command("list-retrievers")
def list_retrievers() -> None:
    """List registered RAG retrieval backends and their runtime availability."""
    from basa_evals.retrieval.registry import RetrieverRegistry

    reg = RetrieverRegistry()
    reg.register_defaults()

    table = Table(title="Registered RAG Retrievers (Tier 3.2)", header_style="bold green")
    table.add_column("Retriever ID", style="bold cyan")
    table.add_column("Backend", justify="center")
    table.add_column("Status", justify="left", min_width=26)

    has_hf = _has_module("torch") and _has_module("transformers")

    for r_id in sorted(reg.list_available()):
        if r_id == "bm25-lexical":
            backend = "lexical"
            status = "[green]Ready (Built-in Okapi BM25)[/green]"
        elif r_id in ("multilingual-e5-small", "bge-m3"):
            backend = "dense"
            if has_hf:
                status = f"[green]Ready (HuggingFace {r_id})[/green]"
            else:
                status = "[yellow]Requires `pip install basa-evals\\[downstream]` (transformers, torch)[/yellow]"
        else:
            backend = "custom"
            status = "[green]Registered[/green]"

        table.add_row(r_id, backend, status)

    console.print()
    console.print(table)
    console.print()


@app.command(name="retrieve")
def retrieve(
    suite: str = typer.Option(
        "retrieval_faq", "--suite", "-s", help="Suite name or path to retrieval suite YAML"
    ),
    systems: str | None = typer.Option(
        None, "--systems", help="Comma-separated system IDs to evaluate"
    ),
    retriever: str | None = typer.Option(
        None,
        "--retriever",
        "-r",
        help="Retriever ID to evaluate against (default from suite or 'bm25-lexical')",
    ),
    top_k: int | None = typer.Option(
        None, "--top-k", "-k", help="Maximum top-K cutoff for ranking evaluation (default from suite)"
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory to export JSON and Markdown reports"
    ),
) -> None:
    """Evaluate text normalizers on Tier 3.2 RAG semantic retrieval benchmarks."""
    from basa_evals.reporters.console import ConsoleReporter
    from basa_evals.reporters.markdown import MarkdownReporter
    from basa_evals.retrieval.registry import RetrieverRegistry
    from basa_evals.retrieval.runner import RetrievalRunner

    try:
        suite_cfg, documents, queries, corpus_path, queries_path = load_retrieval_suite(suite)
    except Exception as e:
        console.print(f"[bold red]Configuration/Loading Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    target_sys_ids = (
        [s.strip() for s in systems.split(",")]
        if systems
        else [s.system_id for s in suite_cfg.systems]
    )
    sut_instances = _resolve_systems(target_sys_ids, suite_cfg.systems)

    ret_registry = RetrieverRegistry()
    ret_registry.register_defaults()
    target_ret_id = retriever or suite_cfg.default_retriever or "bm25-lexical"

    try:
        ret_instance = ret_registry.get(target_ret_id)
    except Exception as e:
        console.print(f"[bold red]Error loading retriever '{target_ret_id}':[/bold red] {e}")
        raise typer.Exit(code=2) from e

    effective_top_k = top_k if top_k is not None else suite_cfg.top_k

    console.print(
        f"[bold blue]Running RAG Retrieval Benchmark on {len(queries)} queries over {len(documents)} "
        f"KB docs across {len(sut_instances)} systems using '{ret_instance.retriever_id}'...[/bold blue]"
    )

    try:
        report = RetrievalRunner.run_benchmark(
            documents=documents,
            queries=queries,
            systems=sut_instances,
            retriever=ret_instance,
            suite_name=suite_cfg.name,
            top_k=effective_top_k,
            corpus_path=corpus_path,
            queries_path=queries_path,
        )
    except Exception as e:
        console.print(f"[bold red]Benchmark Execution Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    console_reporter = ConsoleReporter(console=console)
    console_reporter.render_retrieval_benchmark(report)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_file = output_dir / f"retrieval_report_{report.run_id[:8]}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        md_file = output_dir / f"retrieval_report_{report.run_id[:8]}.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(MarkdownReporter.render_retrieval_benchmark(report))

        console.print(f"[dim]Reports written to {json_file} and {md_file}[/dim]")


@app.command("list-judges")
def list_judges() -> None:
    """List registered Tier 3.3 pairwise judges and their runtime availability."""
    from basa_evals.llm.registry import JudgeRegistry

    reg = JudgeRegistry()
    reg.register_defaults()

    table = Table(title="Registered Pairwise Judges (Tier 3.3)", header_style="bold green")
    table.add_column("Judge ID", style="bold cyan")
    table.add_column("Backend", justify="center")
    table.add_column("Status", justify="left", min_width=28)

    has_key = bool(os.environ.get("OPENAI_API_KEY", "").strip())

    for j_id in reg.list_available():
        if j_id == "mock-judge":
            backend = "offline-heuristic"
            status = "[green]Ready (Built-in Deterministic Heuristic)[/green]"
        elif j_id == "openai-judge":
            backend = "openai-compatible"
            if has_key:
                status = "[green]Ready (OPENAI_API_KEY detected)[/green]"
            else:
                status = "[yellow]Requires OPENAI_API_KEY (or --base-url / --api-key-env)[/yellow]"
        else:
            backend = "custom"
            status = "[green]Registered[/green]"

        table.add_row(j_id, backend, status)

    console.print()
    console.print(table)
    console.print()


@app.command(name="judge")
def judge(
    suite: str = typer.Option(
        "judge_pilot", "--suite", "-s", help="Suite name or path to judge suite YAML"
    ),
    systems: str | None = typer.Option(
        None, "--systems", help="Comma-separated system IDs to evaluate"
    ),
    judge_id: str | None = typer.Option(
        None,
        "--judge",
        "-j",
        help="Judge ID to evaluate with (default from suite or 'mock-judge')",
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Model name override for openai-judge (default gpt-4o-mini)"
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="OpenAI-compatible base URL override"
    ),
    api_key_env: str | None = typer.Option(
        None, "--api-key-env", help="Environment variable holding API key (default OPENAI_API_KEY)"
    ),
    allow_empty_key: bool = typer.Option(
        False, "--allow-empty-key", help="Allow empty API key for local Ollama/vLLM endpoints"
    ),
    no_swap: bool = typer.Option(
        False, "--no-swap", help="Disable A/B position-swap debiasing (single-pass mode)"
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Optional sample limit for quick smoke runs"
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory to export JSON and Markdown reports"
    ),
) -> None:
    """Evaluate text normalizers using Tier 3.3 pairwise LLM-as-a-Judge."""
    from basa_evals.llm.registry import JudgeRegistry
    from basa_evals.llm.runner import JudgeRunner
    from basa_evals.reporters.console import ConsoleReporter
    from basa_evals.reporters.markdown import MarkdownReporter

    try:
        suite_cfg, samples, dataset_hashes = load_judge_suite(suite)
    except Exception as e:
        console.print(f"[bold red]Configuration/Loading Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    if limit is not None and limit > 0:
        samples = samples[:limit]

    target_sys_ids = (
        [s.strip() for s in systems.split(",")]
        if systems
        else [s.system_id for s in suite_cfg.systems]
    )
    sut_instances = _resolve_systems(target_sys_ids, suite_cfg.systems)

    judge_registry = JudgeRegistry()
    judge_registry.register_defaults()
    target_judge_id = judge_id or suite_cfg.default_judge or "mock-judge"

    judge_kwargs: dict[str, object] = {}
    if target_judge_id == "openai-judge":
        if model:
            judge_kwargs["model"] = model
        if base_url:
            judge_kwargs["base_url"] = base_url
        if api_key_env:
            judge_kwargs["api_key_env"] = api_key_env
        if allow_empty_key:
            judge_kwargs["allow_empty_key"] = True

    try:
        judge_instance = judge_registry.get(target_judge_id, **judge_kwargs)
    except Exception as e:
        console.print(f"[bold red]Error loading judge '{target_judge_id}':[/bold red] {e}")
        raise typer.Exit(code=2) from e

    swap_positions = (not no_swap) and suite_cfg.swap_positions

    console.print(
        f"[bold blue]Running Tier 3.3 Pairwise Judge Benchmark on {len(samples)} samples "
        f"across {len(sut_instances)} systems using '{judge_instance.judge_id}' "
        f"(swap_positions={swap_positions})...[/bold blue]"
    )

    try:
        report = JudgeRunner().run_benchmark(
            samples=samples,
            systems=sut_instances,
            judge=judge_instance,
            suite_name=suite_cfg.name,
            swap_positions=swap_positions,
            dataset_hashes=dataset_hashes,
        )
    except Exception as e:
        console.print(f"[bold red]Benchmark Execution Error:[/bold red] {e}")
        raise typer.Exit(code=2) from e

    ConsoleReporter(console=console).render_judge_benchmark(report)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_file = output_dir / f"judge_report_{report.run_id[:8]}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        md_file = output_dir / f"judge_report_{report.run_id[:8]}.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(MarkdownReporter.render_judge_benchmark(report))

        console.print(f"[dim]Reports written to {json_file} and {md_file}[/dim]")


def main() -> None:
    """Entry point for basa-eval CLI script."""
    app()


if __name__ == "__main__":
    main()
