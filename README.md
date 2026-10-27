# pdfsum - CLI Summarizer

A convenient and resource-efficient command-line interface (CLI) for summarizing complex documents like PDFs, entire websites using local, zero-token-cost Large Language Models (LLMs) through chunking (no upload limit or external tools required! A workaround to context token limits).

This project demonstrates a full, end-to-end MLOps pipeline designed for maximum efficiency and minimal cost (free minus electricity).

## (Future) Features & Achievements

This solution showcases advanced skills in data pipeline engineering and optimized AI deployment:

*   **Edge AI Integration:** Engineered a complete, zero-token-cost AI pipeline by integrating local LLM inference (`llama.cpp`) with external data parsers, demonstrating proficiency in running high-performance models in a resource-constrained environment.
*   **Automation & Workflow Design:** Developed a robust, end-to-end solution using Bash scripting to automate complex multi-stage data processing (PDF → Text Extraction → LLM Summarization), significantly reducing manual data handling time.
*   **System Optimization:** Architected the solution to prioritize computational efficiency, utilizing local, quantized models (GGUF) over cloud APIs to eliminate variable costs and latency, showcasing a commitment to efficient MLOps.
*   **Data Pipeline Engineering:** Mastered the data flow from unstructured format (e.g. PDF) through extraction layers to structured LLM input, demonstrating strong skills in parsing, pre-processing, and prompt engineering.

## Getting Started

*(Insert future instructions here)*

## History & asking questions

Summaries are kept in a local SQLite database so previous work stays available:

- **View an old summary** reprints one of the last 10 summaries.
- **Ask a question** answers a question about a stored summary using its original source text.

### Where the data lives

The database is created inside the project as `summaries.db` (with `-wal`/`-shm`
sidecars while it is open). Set `CLI_SUMMARISER_DB_PATH` to put it somewhere
else — the test suite uses this to keep off the working tree.

Only the 10 most recent summaries are retained; older rows are dropped as new
ones are saved.

### How questions are answered

The source text of each summary is stored chunk-by-chunk. When a question is
asked, the chunks most relevant to it are selected and only those are sent to
the model, along with the final summary — not the whole document. Answers are
cached in the database keyed on the source, the question, and the exact chunks
used, so repeating a question costs no model call at all.

Relevant chunks are chosen by lexical overlap between the question and each
chunk. That is a cheap heuristic rather than semantic search; it is fast and
works well at this scale, but it is not an embedding index.

## Dependencies

- `click`: For building the command-line interface.
- `pydantic`: For data validation and structured output.
- `llama.cpp`/GGUF Models: For local LLM inference.

---
*Built with a focus on zero-cost, convenience, efficiency and autonomy (privacy is a bonus).*