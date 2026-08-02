"""Function calling through constrained decoding.

The package turns a natural language request into a structured call
``{"name": ..., "parameters": {...}}`` by masking the logits of a small
language model so that only tokens keeping the JSON valid, and
matching the declared argument types, can ever be selected.
"""

__version__ = "1.0.0"
