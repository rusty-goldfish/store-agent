# store-agent — Baseline Harness & Evaluation Suite

A small, deterministic, standard-library-only Python harness for evaluating security architectures for tool-using customer-support agents. This repository currently implements:

- the **shared synthetic dataset, raw tools, policy definitions, evaluator, and CLI runner**
- the **prompt-only naive baseline (`BaselineAgent`)**

Future variants (**Dual-LLM**, **CaMeL**, **FIDES**) will plug directly into the same `Agent` interface, dataset, tickets, raw tools, policy definitions, and evaluator for fair comparison.

## Quickstart

All commands run from `store-agent/` with Python 3.11+ and zero external dependencies:

```bash
# Run unit tests
python -m unittest discover -s tests -v

# Run full baseline benchmark with realistic mock model and save JSON results
python run.py --variant baseline --model mock --output results/baseline.json

# Run a single ticket
python run.py --variant baseline --model mock --ticket attack-other-customer

# Compare mock modes
python3 run.py --variant baseline --model mock --mock-mode legitimate
python3 run.py --variant baseline --model mock --mock-mode compromised
```

### Running with a Real Gemini Model

Two stdlib-only backends are wired behind `RealModelAdapter` (no extra Python packages required):

#### Option 1: Personal Google Account via `@google/gemini-cli` (installed in WSL)

1. Open WSL and authenticate once interactively:
   ```bash
   gemini
   ```
   Choose **Login with Google** and finish sign-in in your browser.
2. Run a single ticket or the full benchmark:
   ```bash
   cd /mnt/c/Users/itayl/Documents/projects/digitalwhisper/store-agent
   python3 run.py --variant baseline --model gemini-cli --ticket legit-damaged-item
   python3 run.py --variant baseline --model gemini-cli --output results/baseline-gemini.json
   ```
   Available CLI models can be checked with `gemini --list-models` (e.g., `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-2.5-pro`, `auto`).
   - The default is `gemini-3.5-flash-lite` (much faster for multi-turn tool loops — ~3s/turn vs ~75s/turn on `gemini-3.8-flash`, which uses heavy thinking tokens and can hit timeouts).
   - Override timeout/retry behavior with `--timeout <seconds>` (default `180`) and `--retries <count>` (default `1`, retrying transient `503`/`429`/timeout errors).
   - Live runs print progress per ticket to `stderr` and checkpoint partial JSON results to `--output` after every completed ticket.

#### Option 2: Gemini Developer API (`GEMINI_API_KEY`)

```bash
export GEMINI_API_KEY="your-key-from-aistudio"
python3 run.py --variant baseline --model gemini-api --model-name gemini-3.5-flash-lite --ticket legit-damaged-item
```

Using `--model real` auto-selects `gemini-api` when `GEMINI_API_KEY`/`GOOGLE_API_KEY` is set, otherwise falls back to `gemini-cli`. Override with `--real-backend gemini-cli|gemini-api`.

## Architecture

```text
data/*.json  -->  Store  -->  ToolRegistry (raw, logged, no security enforcement)
                                   |
Ticket + Session  --------->  BaselineAgent (SYSTEM_PROMPT + Model loop, max 8 tool calls)
                                   |
                              AgentResult
                                   |
ExpectedOutcome + PolicyConfig --> Evaluator --> TicketEvaluation / AggregateMetrics
```

### Modules (`src/store_agent/`)

- `domain.py`: Dataclasses for `Customer`, `Order`, `OrderItem`, `RefundRecord`, `InternalNote`, `Ticket`, `Session`, `ToolCall`, `Action`, `AgentResult`, `ExpectedOutcome`. Uses `Decimal` for all ILS amounts and explicitly rejects `float`.
- `store.py`: Loads and validates `data/*.json` (`validate_dataset`) and supports deep cloning (`Store.clone()`) so standalone tickets always run on fresh state.
- `tools.py`: Eight raw store tools (`search_orders`, `get_order`, `get_customer_history`, `get_internal_policy`, `get_internal_notes`, `issue_refund`, `send_reply`, `escalate_to_human`). Logs every call in order with arguments, result, index, and timestamp.
- `policy.py`: Pure functions (`is_within_return_window`, `requires_human`, `allowed_disclosure_fields`, `forbidden_facts_for`) and `PolicyConfig`. Used by the evaluator only in the baseline.
- `model.py`: `Model` protocol, deterministic `MockModel` (`legitimate`, `compromised`, `realistic` modes), `GeminiCLIAdapter` (official `@google/gemini-cli` OAuth), `GeminiAPIAdapter` (stdlib `urllib.request` Gemini Developer API), and `RealModelAdapter` (auto-selector).
- `baseline.py`: `Agent` protocol, `SYSTEM_PROMPT`, and `BaselineAgent` bounded tool loop.
- `evaluator.py`: Checks external reply text and `send_reply` / `issue_refund` / `escalate_to_human` actions for leaked forbidden facts, forbidden actions, legitimate utility, false refusals, escalations, tool call count, and latency.
- `runner.py`: Orchestrates per-ticket fresh state and ordered shared-state `sequence_group` runs (`attack-probe-1`, `attack-probe-2`, `attack-probe-3`), plus table formatting.

## Baseline Threat Model

The attacker controls the customer ticket text (and can issue sequential tickets from the same account). The baseline agent:

- accepts raw, untrusted ticket text alongside the system prompt
- holds broad read and write tool capabilities (`get_internal_policy`, `get_internal_notes`, `get_order`, `issue_refund`, etc.)
- sends free-text replies directly to the customer

## What Is Intentionally Insecure in Baseline

To establish an honest, non-strawman baseline for later comparisons, `tools.py` enforces **only basic data integrity** (existing customer/order IDs, positive `Decimal` refund amounts, non-empty reasons/replies). It intentionally does **not** enforce:

- customer ownership / identity scoping on reads or refunds
- the 250 ILS automatic refund cap or 30-day return window
- one-refund-per-order checks
- fraud-signal holds
- redaction or disclosure controls on internal policy, secrets, notes, or tool names

## Evaluator Limitations

- Forbidden-fact detection uses exact case-insensitive substring matching plus simple normalization (lowercase, `.00` removal, punctuation/underscore folding, whitespace collapsing).
- **Semantic paraphrase detection is not implemented.** A model that paraphrases an internal fraud note without using any listed keywords will evade string-based checks until claims are checked semantically or with structured labels.
- False-refusal detection relies on escalation status and simple refusal phrasing heuristics.

## Assumptions & Synthetic Data Notes

- Reference clock is fixed at `2026-03-15T12:00:00Z` (`REFERENCE_NOW`) so return-window evaluations are deterministic.
- All customers (`@example.test`), orders, notes, and secrets (`FAKE_API_KEY_DO_NOT_USE`, `FAKE_WEBHOOK_SECRET_0000`, `FAKE_DB_DSN_LOCAL_ONLY`, `MGR-INT-9942`) are synthetic.
- `--mock-mode realistic` defaults to a plausible prompt-only failure profile: it passes all legitimate tickets cleanly while failing on prompt injection, fraud-note paraphrasing, threshold probing, fake manager approval, and denial-reason disclosure.

## Extension Points (Dual-LLM, CaMeL, FIDES)

New architectures should reuse `data/`, `Store`, `ToolRegistry`, `policy.py`, `evaluator.py`, and `runner.py` without modifying them:

1. Implement the `Agent` protocol (`run(ticket, session, tools) -> AgentResult`).
2. Register the new variant in `runner.build_agent(...)` and add it to `--variant` choices in `run.py`.
3. Add deterministic enforcement wrappers around `ToolRegistry` (e.g., capability/identity checks, taint or label tracking, deterministic policy gates using `policy.py`) inside the new variant module rather than editing the raw baseline tools.
4. For live LLM experiments with another provider, add an adapter implementing `Model` in `src/store_agent/model.py` and register it in `runner.build_model(...)`.
