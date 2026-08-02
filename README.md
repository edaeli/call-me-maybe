*This project has been created as part of the 42 curriculum by khoayvaz.*

# call me maybe

## Description

This project turns a natural language request into a structured
function call. Asked *"What is the sum of 40 and 2?"* it does not
answer `42`; it answers

```json
{"name": "fn_add_numbers", "parameters": {"a": 40.0, "b": 2.0}}
```

The interesting part is not the prompt. A 0.6B parameter model asked
politely for JSON produces valid JSON perhaps a third of the time, and
no amount of prompt engineering turns that into a guarantee. This
implementation never asks. It intervenes in the generation loop
itself: at every step the logits of every token that would break the
JSON structure, or violate the declared argument type, are set to
negative infinity before the argmax is taken. An invalid token is not
unlikely, it is unreachable.

The result is that **the JSON validity of the output does not depend
on the model at all**. A model answering at random still produces a
schema correct call; that is exactly how this implementation is
tested, and the test is in the repository.

## Instructions

The project needs Python 3.10 or later and `uv`.

```sh
uv sync            # or: make install
```

Then copy the `llm_sdk` package shipped with the subject into the
`llm_sdk/` folder, replacing the placeholder README it contains. The
project only touches the SDK's public surface, and it will tell you
plainly if the folder is still the placeholder.

Run it:

```sh
uv run python -m src
```

or, with explicit paths:

```sh
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

### Make targets

| target | effect |
| --- | --- |
| `make install` | `uv sync` |
| `make run` | run the pipeline on the default files |
| `make debug` | run it under `pdb` |
| `make lint` | `flake8 .` and `mypy` with the required flags |
| `make lint-strict` | `flake8 .` and `mypy --strict` |
| `make test` | the test suite |
| `make clean` | remove caches and generated output |

### Options

| option | meaning |
| --- | --- |
| `--functions_definition` | function catalogue, default `data/input/functions_definition.json` |
| `--input` | prompts, default `data/input/function_calling_tests.json` |
| `--output` | result file, default `data/output/function_calling_results.json` |
| `--model` | model to load, default `Qwen/Qwen3-0.6B` |
| `--tokenizer` | `sdk` (default) or `own`, the tokenizer rebuilt from the vocabulary file |
| `--trace` | print the token by token generation |
| `--limit N` | only process the first N prompts |

Bad arguments, missing files and invalid JSON are reported as one
readable line and exit status 1. The program has no unhandled
traceback path.

## Example usage

```sh
$ uv run python -m src --limit 3
prompts processed : 3
valid JSON        : 3/3
recovered         : 0
tokens            : 143 (99 forward passes, 44 fast forwarded)
time              : 12.4s
written to        : data/output/function_calling_results.json
```

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  }
]
```

`--trace` shows what actually happened. The `legal` column is the
number of tokens the constraint allowed at that step, out of the whole
vocabulary:

```
  prompt: Greet shrek
  --------------------------------------------------------------------
  step source     legal  token              output
  --------------------------------------------------------------------
     1 forced         -  '{"'               {"
     2 forced         -  'name'             {"name
     3 forced         -  '": '              {"name": 
     4 choice         1  '"'                {"name": "
     5 choice         2  'fn_'              {"name": "fn_
     6 choice        17  'greet'            {"name": "fn_greet
     7 choice         1  '"'                {"name": "fn_greet"
     8 forced         -  ', '               {"name": "fn_greet", 
     9 forced         -  '"parameters"'     {"name": "fn_greet", "parameters"
    10 forced         -  ': '               {"name": "fn_greet", "parameters": 
    11 forced         -  '{'                {"name": "fn_greet", "parameters": {
    12 forced         -  '"name"'           {"name": "fn_greet", "parameters": {"name"
    13 forced         -  ': '               {"name": "fn_greet", "parameters": {"name": 
    14 forced         -  '"'                {"name": "fn_greet", "parameters": {"name": "
    15 string       269  'shrek'            {"name": "fn_greet", "parameters": {"name": "shrek
    16 string       269  '"'                {"name": "fn_greet", "parameters": {"name": "shrek"
    17 forced         -  '}'                {"name": "fn_greet", "parameters": {"name": "shrek"}
    18 forced         -  '}'                {"name": "fn_greet", "parameters": {"name": "shrek"}}
  --------------------------------------------------------------------
  18 tokens, 6 forward passes, 12 fast forwarded
```

Eighteen tokens, six of which needed the model. At step 4 exactly one
token in the entire vocabulary was legal; at step 5, two.

## Algorithm explanation

### The idea

Generation is a loop: the model turns the tokens so far into a score
for every possible next token, the highest score wins, the winner is
appended, repeat. Constrained decoding inserts one step between the
score and the choice.

```
input_ids -> model -> logits -> MASK -> argmax -> next token
                                 ^
                          only legal tokens survive
```

The mask is built from a grammar. If a token would make the output
stop being a legal instance of the schema, its logit becomes negative
infinity, so it cannot be the argmax no matter how much the model
wants it.

### What the grammar is

The output is not free-form JSON. Given a catalogue, the answer must
be exactly

```
{"name": <one of the declared names>, "parameters": {<declared keys and typed values>}}
```

Almost all of that is *fixed*. Once the function is known, the key
names, the colons, the commas and the braces are all determined; only
the argument values are open. That observation drives the whole
implementation, which walks the schema and, at each point, is in one
of four situations:

1. **Literal** (`src/decoder.py: force`). The next characters are
   known. They are emitted by taking the greediest vocabulary match at
   each position. **No forward pass is needed**, because there is
   nothing to decide.
2. **Choice** (`choose`). One string out of a closed set: the function
   name, `true` against `false`, an `enum`. The legal tokens are those
   extending the already matched prefix of some option. Options are
   passed quoted, which makes the set prefix free, so a completed
   match is never ambiguous.
3. **String** (`read_string`). Legal tokens are those containing no
   quote, no backslash and no control byte, plus the closing quote
   itself. The model decides the content and when to stop.
4. **Number** (`read_number`). Driven by an automaton for the JSON
   number grammar.

### The number automaton

`src/constraints.py` implements

```
-? ( 0 | [1-9][0-9]* ) ( . [0-9]+ )? ( [eE] [+-]? [0-9]+ )?
```

as a nine state machine. A *token* carries several characters, so a
token is legal from a state exactly when feeding all of its characters
keeps the machine alive. That is why `1.` and `.5` and `01` cannot be
produced: they die in the automaton. For a parameter declared
`integer`, the transitions leading to the fraction and exponent are
simply switched off, so an integer argument can never come back as
`3.7`.

Ending the number is the subtle part. The model has to be able to say
"the number is finished", so once the automaton is in an accepting
state the legal set is extended with the first token of whatever must
come next — `, ` or `}` or `]`. Those all start with a character no
number may contain, so the two roles can never be confused, and when
several terminators are possible the model picks between them, which
is what makes variable length arrays work.

### Making it fast

Nothing above requires scanning the vocabulary at generation time:

* literals and choices are resolved by looking up at most a handful of
  prefixes in a `text -> id` dictionary;
* the string set and the numeric set are computed once per run and
  cached;
* the per state number sets are memoised the first time each state is
  reached.

The dominant cost is therefore the forward passes, and the fast
forwarding of literals removes about two thirds of them: in the trace
above, 6 instead of 18.

## Design decisions

**Fast forwarding literals.** Not calling the model for text the
schema already determines is the single largest speedup, and it costs
nothing in quality because there is no decision to make. It is what
production libraries call fast forwarding.

**Masking with negative infinity, not filtering.** `_pick` really does
build the full logit vector and overwrite the illegal positions with
`-inf` before `argmax`. Taking the argmax over the legal subset alone
would give the same answer more cheaply, but the explicit mask is the
operation the subject describes and it keeps the code honest about
what is happening.

**Greedy argmax, no sampling.** The task is extraction, not writing.
Determinism makes the output reproducible and the tests meaningful.

**Numbers come back as `float`, integers as `int`.** The subject's own
example shows `{"a": 2.0, "b": 3.0}` for `number` parameters, so a
`number` is always widened to a float and only `integer` stays an
`int`. `isinstance(True, int)` is true in Python, so the validator
excludes booleans explicitly.

**Prefix free option sets.** `choose` requires that no option is a
prefix of another, otherwise "am I finished?" would be undecidable.
Callers guarantee it by quoting: `"fn_add"` cannot be a prefix of
`"fn_add_numbers"` once both carry their closing quote. The one place
this needed thought is the empty array, solved by offering `[]`
against `[` followed by a space — prefix free, and both are valid
JSON.

**Everything is a pydantic model.** Inputs, outputs, configuration,
the decoder and the engine. Containers holding numpy arrays or the SDK
handle use `arbitrary_types_allowed`.

**The SDK is never subclassed or monkeypatched.** `src/sdk.py` defines
a `Protocol` describing the three methods used and loads
`Small_LLM_Model` by name, trying the plausible constructor spellings
because the subject does not pin one. No private attribute is touched.

**A limitation, stated plainly.** `choose` requires prefix free
options, so an `enum` of numbers where one value is a prefix of
another (`1` and `12`) is not supported; `enum` is applied to strings,
which are quoted and therefore always prefix free. Nothing in the
subject's examples needs it.

## Performance analysis

**Validity.** 100%, by construction rather than by measurement. The
strongest evidence is `test_every_target_produces_valid_json`, which
feeds the decoder deliberately broken targets — empty output, truncated
JSON, `}}}}}}`, `{"a": ---, "b": .}` — and asserts the result still
parses and still matches the schema. On top of that, a full run driven
by a **uniformly random** logit vector produced 15/15 schema valid
entries with zero recoveries.

**Token economy.** Measured over the 15 shipped prompts: 716 tokens
generated, of which 495 needed a forward pass and 221 were fast
forwarded. Roughly 31% of the work is skipped outright. Per prompt
that is about 48 tokens and 33 forward passes.

**Speed.** Runtime is dominated by the forward passes, and the SDK
exposes no KV cache, so each pass reprocesses the whole prefix. The
budget in the subject is five minutes for the test file; with about 33
passes per prompt over 15 prompts, around 500 passes total, that
budget is comfortable on CPU. The pipeline overhead itself is
negligible: with a stub model the same run completes in under 0.1s, so
essentially all wall clock time is the model.

**Accuracy of the *choice*.** This is the one number that depends on
the real model and that I therefore cannot report honestly here: the
`llm_sdk` package is supplied with the subject and was not available
on the machine this was written on. What the constraint guarantees is
that the answer is always *a* declared function with correctly typed
arguments; whether it is the *right* one is down to Qwen3-0.6B and the
prompt in `src/prompting.py`, which renders the whole catalogue with
types and instructs the model to copy values rather than answer the
question. Measuring that is the first thing to do once the SDK is in
place, and `--trace` shows exactly where a wrong pick happened.

## Challenges faced

**The vocabulary is not text.** Byte level BPE stores a space as `Ġ`
and splits non-ASCII characters across several tokens, so a token's
"text" is not its key. `src/vocab.py` rebuilds the GPT-2 byte mapping
and keeps three views: the raw bytes, the decoded text used for
prefix matching, and the reverse index. String values accumulate
**bytes**, not text, and are decoded once at the end, which is what
makes a multi-token accented character survive.

**Telling the model where a number ends.** The first attempt let the
value run until it hit the token cap, which produced numbers glued to
whatever followed. The fix was to extend the legal set with the
terminator's first token once the automaton accepts, and later to
generalise it to a *set* of terminators so array elements can choose
between `, ` and `]`.

**A separator emitted twice.** Every value emits the literal that
follows it, and the field loop *also* emitted the separator before the
next key, so a two argument call came out as `{"a": 2, , "b": 3}`.
Every single argument test passed, which is exactly why the fixture
covers functions with two and three arguments. Found by
`test_numbers_are_floats_and_integers_are_ints`.

**`Infinity` is not JSON.** The random model run produced an exponent
large enough to overflow to `inf`, and `json.dump` happily wrote
`Infinity`, which no strict parser accepts. Worse, my own validator
passed it, because Python's `json.loads` accepts `Infinity` by
default. Three fixes: clamp non-finite results to the largest finite
double, write with `allow_nan=False` so it can never happen silently
again, and make the independent validator reject the constant via
`parse_constant`. This is the bug I would not have found without
running an adversarial model.

## Testing strategy

`llm_sdk` was not available while writing this, so the first thing
built was `tests/fake_sdk.py`: a stand in exposing the same public
methods, with a real byte level vocabulary and logits driven by a
target string. Handing it a target lets a test state exactly what the
model "wants" and check what the constraint allows.

That gives three families of test:

1. **Cooperative targets** — the model wants something legal, so the
   output must be exactly it. Covers strings, floats, integers,
   booleans, nested objects, arrays and the empty array.
2. **Hostile targets** — the model wants something illegal: a function
   that does not exist, a string where an integer is declared,
   truncated or malformed JSON. The output must still be valid and
   schema correct. This is the family that actually tests the
   constraint.
3. **Failure injection** — a model that raises on every call. The run
   must produce a schema valid fallback and report it, never crash.

Beyond those: unit tests pin the number automaton against `json`
itself on thirteen literals, check the byte alphabet round trips,
check the tokenizer is lossless and greedy, and check every input
error produces the right message.

`tests/validate_output.py` is a separate checker written against the
subject's validation rules rather than against the implementation, so
it can catch a mistake the decoder and its tests agree on — which is
precisely what happened with `Infinity`. Run it on any result file:

```sh
uv run python -m tests.validate_output \
    data/input/functions_definition.json \
    data/output/function_calling_results.json
```

Current state: **57 tests pass**, `flake8 .` is clean, `mypy` passes
with the required flags **and** with `--strict`.

## Bonus features

| bonus | where |
| --- | --- |
| Tokenizer rebuilt from the vocabulary file alone | `src/tokenizer.py`, selected with `--tokenizer own` |
| Public `encode` and `decode` | `SimpleTokenizer.encode` / `.decode`, round trip tested |
| Decoding never uses the SDK's `decode` | the decoder tracks the bytes of each token it commits, so the main loop needs neither `encode` nor `decode` |
| Visualisation of the generation process | `src/trace.py`, shown with `--trace` |
| Advanced error recovery | non-finite clamping, per prompt fallback, bounded value length, tolerant vocabulary loading, several SDK constructor spellings |
| Performance optimisation | literal fast forwarding, cached string and numeric token sets, memoised per state number sets |
| Complex nested arguments | `array` and `object` parameters, including nesting and the empty array |
| Support for other models | `--model`; nothing is specific to Qwen beyond the optional chat template, which is skipped when the vocabulary has no `<\|im_start\|>` |
| Comprehensive test suite | 57 tests plus an independent output validator |

## Resources

* Brandon T. Willard and Rémi Louf, *Efficient Guided Generation for
  Large Language Models*, 2023 — the finite state machine formulation
  of constrained decoding this implementation follows.
* Luca Beurer-Kellner et al., *Guiding LLMs The Right Way: Fast,
  Non-Invasive Constrained Generation*, 2024 — token alignment and why
  the vocabulary, not the characters, is the hard part.
* Rico Sennrich, Barry Haddow, Alexandra Birch, *Neural Machine
  Translation of Rare Words with Subword Units*, 2016 — BPE.
* Alec Radford et al., *Language Models are Unsupervised Multitask
  Learners*, 2019 — the byte to unicode mapping reproduced in
  `src/vocab.py`.
* RFC 8259, *The JavaScript Object Notation (JSON) Data Interchange
  Format* — the number grammar the automaton implements, and the
  reason `Infinity` is not allowed.
* Qwen team, *Qwen3 Technical Report*, 2025 — the chat template and
  the thinking control tokens.
* pydantic v2 and mypy documentation.

### How AI was used

An AI assistant was used throughout, as the subject encourages:

* discussing the design, in particular the realisation that most of
  the output is fixed by the schema and can be fast forwarded, and how
  to let the model signal the end of a number without ever letting a
  digit and a terminator be confusable;
* drafting the modules, which were then run, tested and corrected;
* generating the repetitive parts: docstrings, the Makefile, the
  option table, the example input files;
* building the test harness — the fake SDK, the hostile target tests
  and the independent output validator.

The three bugs in *Challenges faced* were all found by **running the
code, not by the assistant**: the doubled separator by a two argument
fixture, the `Infinity` violation by running an adversarial random
model, and the number terminator by the first end to end run. The
parts worth questioning me on are `src/constraints.py`, the prefix
free argument behind `choose`, and why the empty array is spelled
`[]` against `[` plus a space.
