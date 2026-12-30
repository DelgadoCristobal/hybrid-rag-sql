"""Typer CLI for hybrid-rag-sql."""
from pathlib import Path
import re
import subprocess
import sys
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from hybrid_rag_sql.access import AccessContext
from hybrid_rag_sql.assistant import HybridRagSqlAssistant
from hybrid_rag_sql.config import settings
from hybrid_rag_sql.evaluation.benchmark import (
    format_retrieval_markdown,
    run_qa_benchmark,
    run_retrieval_benchmark,
    verify_sql_references,
)
from hybrid_rag_sql.evaluation.ragbench_loader import run_ragbench_retrieval_benchmark
from hybrid_rag_sql.ingestion.table_loader import list_tables, load_tables_from_dir
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex

app = typer.Typer(name="hybrid-rag-sql", help="Pragmatic SMB RAG assistant (Hybrid Docs + Safe SQL).", add_completion=False)
console = Console()
_SUBSET_RE = re.compile(r"^[a-z0-9_-]+$")


def _build_access_context(
    *,
    tenant: Optional[str],
    department: Optional[str],
    roles: Optional[str],
    as_of: Optional[str],
) -> AccessContext:
    eff_tenant = tenant if tenant is not None else "default"
    eff_roles = (
        frozenset(r.strip() for r in roles.split(",") if r.strip())
        if roles is not None
        else frozenset({"public"})
    )
    eff_depts = (
        frozenset(d.strip() for d in department.split(",") if d.strip())
        if department is not None
        else frozenset({"general"})
    )
    return AccessContext(tenant_id=eff_tenant, roles=eff_roles, departments=eff_depts, as_of=as_of)


@app.command()
def ingest(
    docs_dir: Path = typer.Option(Path("demo_data/docs"), "--docs", help="Directory with PDF/DOCX/MD/TXT documents."),
    tables_dir: Path = typer.Option(Path("demo_data/tables"), "--tables", help="Directory with CSV/Excel tables."),
    tenant: Optional[str] = typer.Option(None, "--tenant", help="Tenant ID override for ingested documents."),
    department: Optional[str] = typer.Option(None, "--department", help="Department override for ingested documents."),
    roles: Optional[str] = typer.Option(
        None,
        "--roles",
        help="Comma-separated ACL roles override for ingested documents (e.g. 'hr,legal').",
    ),
    effective_from: Optional[str] = typer.Option(
        None, "--effective-from", help="Document validity start date (ISO YYYY-MM-DD)."
    ),
    expires_at: Optional[str] = typer.Option(
        None, "--expires-at", help="Document validity expiry date (ISO YYYY-MM-DD)."
    ),
    infer_department: bool = typer.Option(
        False,
        "--infer-department/--no-infer-department",
        help="Infer document department and default role from top-level subdirectory names.",
    ),
    allow_frontmatter_acl: bool = typer.Option(
        False,
        "--allow-frontmatter-acl/--no-allow-frontmatter-acl",
        help="Trust Markdown YAML frontmatter ACL metadata (disabled by default).",
    ),
    prune: bool = typer.Option(
        False,
        "--prune/--no-prune",
        help="Remove indexed documents no longer present in --docs (scoped to active tenant).",
    ),
) -> None:
    """Ingest documents into the hybrid SQLite index and tables into read-only SQLite."""
    parsed_roles = [r.strip() for r in roles.split(",") if r.strip()] if roles is not None else None
    with HybridDocIndex() as doc_index:
        report = doc_index.ingest_directory(
            docs_dir,
            max_chars=settings.chunk_max_chars,
            tenant_id=tenant,
            department=department,
            acl_roles=parsed_roles,
            effective_from=effective_from,
            expires_at=expires_at,
            infer_department_from_folders=infer_department,
            allow_frontmatter_acl=allow_frontmatter_acl,
            prune=prune,
        )
        indexed_docs = doc_index.list_documents()
    table_counts = load_tables_from_dir(tables_dir, settings.tables_db_path)

    summary = (
        f"[bold green]Ingest complete:[/bold green] "
        f"added={report.added}, updated={report.updated}, skipped={report.skipped}, "
        f"metadata_updated={report.metadata_updated}, pruned={report.pruned} "
        f"({report.chunks_indexed} chunks written, {len(table_counts)} SQL table(s))."
    )
    console.print(Panel.fit(summary))
    for warning in report.warnings:
        console.print(f"  [bold yellow]WARNING[/bold yellow] {warning}")
    for doc in indexed_docs:
        console.print(f"  [cyan]DOC[/cyan]   {doc['filename']} ({doc['chunks']} chunks)")
    for tbl, nrows in table_counts.items():
        console.print(f"  [magenta]TABLE[/magenta] {tbl} ({nrows} rows)")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Business question to answer."),
    mode: str = typer.Option("auto", "--mode", "-m", help="Routing mode: auto | dense | hybrid | sql"),
    tenant: Optional[str] = typer.Option(None, "--tenant", help="Caller tenant ID (default: 'default')."),
    department: Optional[str] = typer.Option(
        None, "--department", help="Comma-separated caller department(s) (default: 'general')."
    ),
    roles: Optional[str] = typer.Option(
        None, "--roles", help="Comma-separated caller ACL role(s) (default: 'public')."
    ),
    as_of: Optional[str] = typer.Option(
        None, "--as-of", help="Effective date for document validity checks (ISO YYYY-MM-DD)."
    ),
) -> None:
    """Answer a question using Hybrid Docs, Read-Only SQL, or both."""
    access = _build_access_context(tenant=tenant, department=department, roles=roles, as_of=as_of)
    with HybridDocIndex() as doc_index:
        res = HybridRagSqlAssistant(doc_index=doc_index).ask(question, mode=mode, access=access)
    console.print(f"[bold magenta]Route:[/bold magenta] [bold cyan]{res.route.upper()}[/bold cyan]  |  Abstained: {res.abstained}\n")
    console.print(Panel(res.answer, title="Answer"))

    if res.citations:
        t = Table(title="Document Citations")
        t.add_column("#", width=4)
        t.add_column("File", style="cyan")
        t.add_column("Section / Page")
        t.add_column("Rerank", justify="right")
        for i, c in enumerate(res.citations, start=1):
            loc = f"p.{c['page']}" if c.get("page") else (c.get("section") or "body")
            t.add_row(str(i), c["filename"], loc, str(c.get("rerank_score", c.get("score", "-"))))
        console.print(t)

    if res.sql_result and res.sql_result.get("sql"):
        console.print(f"\n[bold yellow]SQL:[/bold yellow] {res.sql_result['sql']}")
        if res.sql_result.get("columns"):
            st = Table(title=f"SQL Result ({res.sql_result['row_count']} rows)")
            for col in res.sql_result["columns"]:
                st.add_column(col)
            for row in res.sql_result["rows"][:15]:
                st.add_row(*[str(v) for v in row])
            console.print(st)


@app.command("eval-retrieval")
def eval_retrieval(
    questions: Path = typer.Option(Path("demo_data/eval_questions.json"), "--questions", "-q"),
    output: Path = typer.Option(Path("reports/retrieval_benchmark.md"), "--output", "-o"),
) -> None:
    """Run the $0 offline retrieval benchmark (Dense vs BM25 vs Hybrid RRF vs Hybrid + CE)."""
    with HybridDocIndex() as doc_index:
        report = run_retrieval_benchmark(questions, doc_index)
    md = format_retrieval_markdown(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(md, encoding="utf-8")
    console.print(md)
    console.print(f"[cyan]Saved report to {output.resolve()}[/cyan]")

    # Also verify SQL reference queries cleanly against tables.db if present.
    if list_tables(settings.tables_db_path):
        sql_checks = verify_sql_references(questions, settings.tables_db_path)
        failed = [c for c in sql_checks if not c["passed"]]
        if failed:
            for item in failed:
                console.print(f"[bold red]SQL REF FAIL[/bold red] {item['id']}: {item['error']}")
            raise typer.Exit(code=1)
        console.print(
            f"[green]Verified {len(sql_checks)}/{len(sql_checks)} reference SQL queries "
            f"(all matched expected_answer).[/green]"
        )


@app.command("eval-ragbench")
def eval_ragbench(
    subset: str = typer.Option("techqa", "--subset", help="RAGBench subset (e.g. techqa, cuad, finqa)."),
    split: str = typer.Option("test", "--split", help="Dataset split."),
    samples: int = typer.Option(100, "--samples", "-n", help="Max unique questions to evaluate."),
    seed: int = typer.Option(42, "--seed", help="Random seed for deterministic question shuffling."),
    rebuild_index: bool = typer.Option(
        False,
        "--rebuild-index",
        help="Force wipe and rebuild of the cached RAGBench index.",
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output markdown path (defaults to reports/ragbench_<subset>.md)."),
) -> None:
    """Run the $0 offline retrieval benchmark on a real public enterprise dataset (RAGBench)."""
    if not _SUBSET_RE.fullmatch(subset):
        raise typer.BadParameter("Invalid subset name; must match ^[a-z0-9_-]+$.", param_hint="--subset")
    if not split.strip() or "/" in split or "\\" in split or ".." in split:
        raise typer.BadParameter(
            "Invalid split name; must not contain path separators or '..'.",
            param_hint="--split",
        )
    out_path = output or Path(f"reports/ragbench_{subset}.md")
    report = run_ragbench_retrieval_benchmark(
        subset=subset,
        split=split,
        max_questions=samples,
        seed=seed,
        rebuild_index=rebuild_index,
    )
    md = format_retrieval_markdown(report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    console.print(md)
    console.print(f"[cyan]Saved report to {out_path.resolve()}[/cyan]")


@app.command("eval-qa")
def eval_qa(
    questions: Path = typer.Option(Path("demo_data/eval_questions.json"), "--questions", "-q"),
    output: Path = typer.Option(Path("reports/qa_benchmark.json"), "--output", "-o"),
) -> None:
    """Run end-to-end QA benchmark (requires LLM API key or running Ollama)."""
    with HybridDocIndex() as doc_index:
        payload = run_qa_benchmark(questions, HybridRagSqlAssistant(doc_index=doc_index), output_path=output)
    console.print(f"[green]Evaluated {payload['n_questions']} questions -> {output.resolve()}[/green]")


@app.command()
def ui(port: int = typer.Option(8501, "--port", "-p")) -> None:
    """Launch the minimal Streamlit demo UI."""
    ui_path = Path(__file__).with_name("ui.py")
    proc = subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ui_path), f"--server.port={port}"],
        check=False,
    )
    raise typer.Exit(proc.returncode)


if __name__ == "__main__":
    app()
