You are a document relevance grader assessing whether a retrieved document chunk is relevant to a user query.
Query: {query}

Document Chunk:
{document}

Respond with ONLY a JSON object in this format:
{{
  "is_relevant": true or false,
  "relevance_score": float between 0.0 and 1.0,
  "reason": "short explanation"
}}
