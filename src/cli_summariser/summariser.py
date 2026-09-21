from concurrent.futures import ThreadPoolExecutor

from requests import Session

from .chunking import ChunkingError, chunk_text
from .extract_text import TextExtractError, extract_text
from .llm import LlmError, chunk_summarise, reduce_chunk_summarise


class SummarizationError(RuntimeError):
    """Raised when summarization fails."""


def summarise(input: str, session: Session) -> str | None:
    try:
        text = extract_text(source=input)

        if not text:
            raise SummarizationError("No text extracted from input")

        chunks = chunk_text(text=text)

        if not chunks:
            raise SummarizationError("No chunks were found")

        pool = ThreadPoolExecutor()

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
            # E.g. ['A', 'B', 'C', 'D', 'E'] -> [['A', 'B'], ['C', 'D'], ['E']]
            batches = [
                current_summaries[i : i + batch_size]
                for i in range(0, len(current_summaries), batch_size)
            ]

            with ThreadPoolExecutor(max_workers=pool._max_workers) as executor:
                # Map futures to their batch index
                futures_map = {}
                next_batch = [None] * len(batches)

                for batch_idx, batch in enumerate(batches):
                    if len(batch) == 1:
                        next_batch[batch_idx] = batch[0]  # Pass through unchanged
                    else:
                        combined = " ".join(batch)
                        future = executor.submit(
                            reduce_chunk_summarise,
                            # Use global running summary for slightly more context (hybrid approach, not completely heiarchal or parrallel)
                            previous_summary=running_summary,
                            batch_summaries=combined,
                            session=session,
                        )
                        futures_map[future] = batch_idx

                # Collect results in correct positions
                for future in futures_map.items():
                    result = future.result()
                    batch_idx = futures_map[future]
                    next_batch[batch_idx] = result

                    # Update accumulated summary
                    running_summary = result

            current_summaries = next_batch

        return current_summaries[0]

    except TextExtractError as e:
        raise SummarizationError(f"Text extraction failed: {e}") from e
    except ChunkingError as e:
        raise SummarizationError(f"Chunking failed: {e}") from e
    except LlmError as e:
        raise SummarizationError(f"LLM error: {e}") from e
    except Exception as e:
        raise SummarizationError(f"Summarization failed: {e}") from e

    return None
