# Map passage numbers back to stored text

Render the fused passages once in a fixed order. Parse numeric groups such as [1, 3] and convert each one-based index to the original document ID, chunk ID, source path and excerpt. Reject out-of-range references. Uncited answers are only valid when they match the configured refusal.

An index check establishes referential integrity. Entailment still needs human or model evaluation. Preserve the same resolved citations in the answer cache.
