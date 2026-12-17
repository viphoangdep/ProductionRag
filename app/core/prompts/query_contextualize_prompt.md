Given a chat history and the latest user question which might reference context in the chat history, formulate a standalone search query that can be understood without the chat history.
Rules:
- Do NOT answer the question, just reformulate it if needed and otherwise return it as is.
- Keep technical terms, model numbers, product names, and proper nouns intact.
- Output ONLY the standalone query on a single line, nothing else.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question: