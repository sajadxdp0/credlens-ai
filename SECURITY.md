# Security Policy

## Scope

CredLens AI is a **portfolio/demo system on synthetic data**. It contains no
real customer data and must not be pointed at real applicants without a
production hardening pass (auth, secrets management, PII governance, legal
review of fairness/adverse-action outputs).

## Reporting a vulnerability

Please report privately via
[GitHub Security Advisories](https://github.com/sajadxdp0/credlens-ai/security/advisories/new)
rather than a public issue. Include reproduction steps and impact. Maintainers
aim to acknowledge within a few days.

## Built-in safeguards (defence in depth)

- **No secrets in the repo:** configuration is environment-only
  (`.env.example`); never commit a real `AI_API_KEY`.
- **PII guardrails:** free text is redacted (SSN/card/email/phone) before any
  LLM prompt; structured applicant fields travel as tool JSON only.
- **Prompt-injection screen:** hits block the LLM path and force the local
  deterministic drafter; findings are trace-recorded.
- **Least-privilege agent:** the LLM cannot approve, disburse, or write to
  any system; its citations and recommendation are machine-verified.
- **Input validation:** Pydantic bounds on every API field.
- **Model artifacts are trusted code:** bundles are joblib/pickle files.
  Only ever load artifacts you trained yourself (`python -m app.train`) —
  never load a bundle from an untrusted source.
- **Responses don't echo raw user text:** policy/agent answers reference the
  redacted question, not the original submission.

## Deployment guidance

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): put TLS in front, keep the
service on a private network, restrict egress, and set a real
`SECRET_KEY`-equivalent posture for any authenticated fork of this design.
