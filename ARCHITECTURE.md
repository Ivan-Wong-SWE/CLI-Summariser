# Architecture

```mermaid
flowchart LR
    User[User] --> CLI[Interactive CLI<br/>Click + Questionary]
    CLI -->|URL / PDF / text file| Extract[Text extraction<br/>requests + BeautifulSoup / pypdf / pathlib]
    Extract --> Chunk[Context-aware chunking<br/>local GGUF tokenizer]
    Chunk -->|source chunks| Summarise[Map/reduce summarisation]
    Summarise -->|HTTP chat completions| Server[llama-server<br/>llama.cpp + GGUF model]
    Server --> Summarise
    Summarise -->|summary + chunks| Store[(SQLite<br/>summaries, chunks, QA cache)]
    CLI -->|view summary / ask question| Query[Question answering]
    Query --> Store
    Store --> Retrieval[Relevant chunk retrieval]
    Retrieval --> Query
    Query -->|context + question| Server
    Server --> Query
    Query -->|cached answer| Store
    Docker[Docker Compose<br/>CPU or CUDA] -. packages and runs .-> CLI
    Docker -. starts local server .-> Server
```

The CLI starts and checks the local `llama-server` process for its session. New summaries flow through extraction, chunking, parallel chunk summarisation, and map/reduce consolidation before the summary and source chunks are saved in SQLite. Questions retrieve relevant stored chunks, use the same local model, and cache answers in SQLite.
