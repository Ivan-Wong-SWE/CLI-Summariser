from concurrent.futures import ThreadPoolExecutor

from requests import Session

from .chunking import ChunkingError, chunk_text
from .extract_text import TextExtractError, extract_text
from .llm import LlmError, chunk_summarise, reduce_chunk_summarise


class SummarisationError(RuntimeError):
    """Raised when summarization fails."""


async def summarise(input: str, session: Session) -> str | None:
    try:
        text = extract_text(source=input)

        if not text:
            raise SummarisationError("No text extracted from input")

        chunks = chunk_text(text=text)

        if not chunks:
            raise SummarisationError("No chunks were found")

        pool = ThreadPoolExecutor()
        session = Session()
        # Summarise each chunk
        with ThreadPoolExecutor(max_workers=pool._max_workers) as executor:
            futures = [
                executor.submit(chunk_summarise, chunk, session) for chunk in chunks
            ]
            chunk_summaries = [f.result() for f in futures]

        if len(chunk_summaries) == 1:
            return chunk_summaries[0]

        # Hierarchically reduce summaries
        current_summaries = chunk_summaries
        running_summary = ""
        batch_size = 2

        while len(current_summaries) > 1:
            # Chunk summaries are split into pairs to be reduced
            batches = [
                current_summaries[i : i + batch_size]
                for i in range(0, len(current_summaries), batch_size)
            ]

            with ThreadPoolExecutor(max_workers=pool._max_workers) as executor:
                futures_map = {}
                next_batch: list[str] = [""] * len(batches)

                for batch_idx, batch in enumerate(batches):
                    if len(batch) == 1:
                        next_batch[batch_idx] = batch[0]  # Pass through unchanged
                    else:
                        combined = " ".join(batch)
                        future = executor.submit(
                            reduce_chunk_summarise,
                            previous_summary=running_summary,
                            batch_summaries=combined,
                            session=session,
                        )
                        futures_map[future] = batch_idx

                for future, batch_idx in futures_map.items():
                    result = future.result()
                    next_batch[batch_idx] = result

                    # Update accumulated summary
                    running_summary = result

            current_summaries = next_batch

        return current_summaries[0]

    except TextExtractError as e:
        raise SummarisationError(f"Text extraction failed: {e}") from e
    except ChunkingError as e:
        raise SummarisationError(f"Chunking failed: {e}") from e
    except LlmError as e:
        raise SummarisationError(f"LLM error: {e}") from e
    except Exception as e:
        raise SummarisationError(f"Summarisation failed: {e}") from e
