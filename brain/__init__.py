"""brain: a human-like memory for an LLM agent.

Short-term memory is the last few messages of a chat. Long-term memory is a folder of
markdown notes that link to each other (A-MEM, Zettelkasten style), indexed in SQLite for
keyword search, vector search and link walking.
"""
