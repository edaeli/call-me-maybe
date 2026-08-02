# llm_sdk goes here

This folder is a placeholder. Copy the `llm_sdk` package shipped with
the subject into this location, replacing this file, so that

```python
from llm_sdk import Small_LLM_Model
```

resolves. The project only uses its public methods:

- `get_logits_from_input_ids(input_ids) -> list[float]`
- `get_path_to_vocab_file() -> str`
- `encode(text)` — only when `--tokenizer sdk` is used, which is the
  default; `--tokenizer own` rebuilds the tokenizer from the
  vocabulary file instead and needs neither `encode` nor `decode`.
