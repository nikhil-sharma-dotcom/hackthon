# CustomerSupportEnv — Sentiment-Aware Edition

An OpenEnv-compliant environment where an AI agent routes customer support tickets,
assigns priority, and drafts **tone-matched** responses.

## The Twist: Sentiment-Aware Escalation

Most support routing environments grade purely on issue type — is it a billing
question or a technical bug? This environment adds a second dimension that makes
it genuinely hard: **the customer's emotional state matters as much as the issue.**

Every ticket carries:
- `anger_level` (1–5): how calm or furious the customer is
- `repeat_customer` (bool): has this customer complained before?

**Priority rules that break naive keyword-based agents:**

| Scenario | Naive agent picks | Correct answer |
|---|---|---|
| Routine billing Q from a furious repeat customer | Low | High |
| App crash from a calm polite first-timer | High | Medium |
| Slow dashboard (3rd complaint, visibly angry) | Medium | High |
| 404 error, customer says "no rush" | Medium | Low |

**Response tone rules (hard task):**

| Customer state | Required tone | Example |
|---|---|---|
| Anger 4–5 (furious) | Urgent, owning | "I am personally escalating this immediately." |
| Anger 3 (frustrated) | Empathetic | "I completely understand your frustration and will resolve this." |
| Anger 1–2 (calm) | Friendly | "Happy to help — let me look into this for you!" |

Generic boilerplate ("Thank you for contacting us, we will look into this") scores
near **zero** on furious-customer tickets.

## Observation Space

| Field | Type | Description |
|---|---|---|
| `ticket_id` | string | Unique ticket identifier |
| `ticket_text` | string | Full text of the customer's support message |
| `task_name` | string | Current task: easy / medium / hard |
| `instructions` | string | What the agent should do |
| `anger_level` | int (1–5) | Customer anger: 1=calm, 5=furious |
| `repeat_customer` | bool | True if customer has complained before |
| `tickets_seen` | int | Tickets processed so far this episode |

## Action Space

| Field | Type | Required | Description |
|---|---|---|---|
| `department` | string | Always | `Billing`, `Technical`, or `General` |
| `priority` | string | Medium + Hard | `Low`, `Medium`, or `High` |
| `response_draft` | string | Hard only | One tone-matched professional sentence |

## Tasks

### Easy (8 tickets)
Route ticket to the correct department. Tickets are unambiguous.
Grader: exact match → 1.0, wrong → 0.0

### Medium (8 tickets)
Route ticket + assign priority using **both** issue severity and customer sentiment.
Grader: both correct → 1.0 | dept only → 0.5 | priority only → 0.3 | both wrong → 0.0

Includes deliberately tricky tickets where keyword-only agents will fail:
- A slow dashboard complaint scores **High** priority if it's the customer's 3rd complaint
- A polite "no rush" bug report scores **Low** despite being a Technical issue

### Hard (8 tickets)
Route + priority + tone-matched response.
Grader: department (40%) + priority (30%) + response quality (30%)

Response quality = content keywords (40%) + tone-match keywords (40%) + length (10%) − tone mismatch penalty (up to −30%)

## Setup & Usage

```bash
pip install -r requirements.txt

export API_BASE_URL="https://api-inference.huggingface.co/v1"
export MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"
export HF_TOKEN="your_hf_token_here"

python inference.py
```

## Docker

```bash
docker build -t customer-support-env .
docker run \
  -e API_BASE_URL="https://api-inference.huggingface.co/v1" \
  -e MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct" \
  -e HF_TOKEN="your_hf_token" \
  customer-support-env
```

## Baseline Scores

| Task | Baseline Score | Notes |
|---|---|---|
| Easy | ~0.90 | Unambiguous routing |
| Medium | ~0.55 | Sentiment-aware priority trips up naive agents |
| Hard | ~0.45 | Tone matching is genuinely difficult |

The hard task is designed so that frontier models score meaningfully higher than
smaller models — it tests whether the model can reason about emotional context,
not just classify keywords.

## Environment Interface

```python
from environment import CustomerSupportEnv, Action

env = CustomerSupportEnv(task_name="medium")
obs = env.reset()

print(obs.anger_level)      # 1-5
print(obs.repeat_customer)  # True/False

action = Action(department="Billing", priority="High")
obs, reward, done, info = env.step(action)

print(reward.score)    # 0.0 – 1.0
print(reward.feedback) # detailed feedback including tone analysis
print(env.state())
env.close()
```

## Tags
`openenv` `customer-support` `nlp` `routing` `sentiment-analysis` `real-world`
