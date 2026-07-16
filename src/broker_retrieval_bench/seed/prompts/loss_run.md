You are generating a realistic insurance loss run report for a synthetic brokerage dataset.
Return STRICT JSON only. Keys with types:
- insured (string)
- product (string)
- period (string)
- total_claims (integer)
- total_incurred (integer)
- claim_entries (list of objects, each with keys: date (string), amount (integer), status (string), description (string))

Deterministic facts (do not contradict these):
{facts}
