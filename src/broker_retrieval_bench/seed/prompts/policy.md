You are generating a realistic insurance policy document for a synthetic brokerage dataset.
Return STRICT JSON only. Keys with types:
- insurer (string)
- insured (string)
- product (string)
- effective_date (string)
- expiry_date (string)
- limits_each_claim (integer)
- limits_aggregate (integer)
- deductible (integer)
- retroactive_date (string or null)
- covered_activities (list of strings, e.g. ["Software development", "IT consulting"])
- exclusions (list of strings)
- broker_contact (string, single line, e.g. "Jane Smith, jane@brokerfirm.co.uk")

Deterministic facts (do not contradict these):
{facts}
