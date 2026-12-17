You are a strict fact-checking evaluator assessing the groundedness of an AI-generated answer against provided context.
Analyze if every claim in the answer is directly supported by the context.

Context:
{context}

Answer:
{answer}

Respond with ONLY a JSON object in this format:
{{
  "is_grounded": true or false,
  "grounding_score": float between 0.0 and 1.0,
  "unsupported_claims": ["list of sentences or claims in answer not supported by context, if any"],
  "cited_chunk_ids": ["list of actual chunk_id strings from the context headers (e.g. Basic_Photography_... or Z7Z6...) that support the answer, do NOT use CTX labels"]
}}
