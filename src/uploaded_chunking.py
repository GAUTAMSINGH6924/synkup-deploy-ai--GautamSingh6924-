
import re


class UploadedDocumentChunker:

    def __init__(
        self,
        tokenizer,
        chunk_size=240,
        overlap=40,
        max_tokens=256
    ):

        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk overlap.")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_tokens = max_tokens


    def clean_text(self, text):

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()


    def chunk(self, extraction_result):

        chunks = []
        skipped_pages = 0
        discarded_chunks = 0
        duplicate_chunks = 0
        seen_normalized = set()

        for page in extraction_result["pages"]:

            text = self.clean_text(page["text"])

            if not text or not any(
                char.isalnum() for char in text
            ):
                skipped_pages += 1
                continue

            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False
            )

            offsets = encoded["offset_mapping"]
            total_tokens = len(encoded["input_ids"])

            start = 0
            chunk_number = 0

            while start < total_tokens:

                end = min(
                    start + self.chunk_size,
                    total_tokens
                )

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                chunk_text = text[
                    char_start:char_end
                ].strip()

                token_count = len(
                    self.tokenizer(
                        chunk_text,
                        add_special_tokens=True,
                        truncation=False,
                        verbose=False
                    )["input_ids"]
                )

                # Reduce chunk size if necessary

                while (
                    token_count > self.max_tokens
                    and end > start + 1
                ):

                    end -= 1

                    char_end = offsets[end - 1][1]

                    chunk_text = text[
                        char_start:char_end
                    ].strip()

                    token_count = len(
                        self.tokenizer(
                            chunk_text,
                            add_special_tokens=True,
                            truncation=False,
                            verbose=False
                        )["input_ids"]
                    )

                if token_count > self.max_tokens:
                    raise ValueError(
                        "Unable to create a valid token chunk."
                    )

                # Reject empty and punctuation-only chunks

                if chunk_text and any(
                    char.isalnum()
                    for char in chunk_text
                ):

                    normalized = re.sub(
                        r"\W+",
                        " ",
                        chunk_text.lower(),
                        flags=re.UNICODE
                    ).strip()
                    if normalized in seen_normalized:
                        duplicate_chunks += 1
                    elif normalized:
                        seen_normalized.add(normalized)
                        chunk_number += 1

                        chunks.append({
                            "chunk_id": (
                                f"UPLOAD-{len(chunks) + 1:04d}"
                            ),
                            "document": page["document"],
                            "page": page["page"],
                            "chunk_number": chunk_number,
                            "character_count": len(chunk_text),
                            "token_count": token_count,
                            "token_start": start,
                            "token_end": end,
                            "text": chunk_text
                        })
                    else:
                        discarded_chunks += 1

                else:

                    discarded_chunks += 1

                if end == total_tokens:
                    break

                start = max(
                    start + 1,
                    end - self.overlap
                )

        if not chunks:
            raise ValueError(
                "No usable document chunks were generated."
            )

        return {
            "document": extraction_result["document"],
            "chunks": chunks,
            "total_chunks": len(chunks),
            "skipped_pages": skipped_pages,
            "discarded_chunks": discarded_chunks,
            "duplicate_chunks": duplicate_chunks,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap
        }
