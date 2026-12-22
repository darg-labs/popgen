# Security Policy

## Supported versions

Security fixes land on the `main` branch and ship in the next release; only
the latest release and `main` are supported. Please reproduce issues against
the latest `main` before reporting. Releases and their changes are listed in
[`CHANGELOG.md`](CHANGELOG.md).

## Reporting a vulnerability

Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/darg-labs/popgen/security/advisories/new).
Do not include vulnerability details in public issues, pull requests or discussions.

Please include:

- a description of the vulnerability and the affected component (simulation
  runtime, CLI, scenario parsing, Python bindings, REST/WebSocket API, LLM
  providers, web frontends)
- steps to reproduce, ideally with a minimal scenario file
- the potential impact
- a suggested fix, if you have one

We will acknowledge the report on the advisory thread, keep you updated while we
investigate, and credit you in the published advisory unless you prefer to remain
anonymous.

## Scope

In scope:

- the PopGen simulation runtime, CLI and scenario parsing
- the Python bindings (`popgen-gym`)
- the REST/WebSocket API server (`popgen serve`) and the frontends in `web/`
  and `frontend/`
- dependencies pinned by this repository's lockfiles

Out of scope:

- vulnerabilities in upstream dependencies themselves (please report those upstream;
  we will still bump affected pins here)
- third-party services, including LLM providers such as Ollama, and
  integrations not maintained in this repository

## Safe use

- Treat scenario files and snapshots from untrusted sources as untrusted input,
  and check scenarios with `popgen validate` before running them.
- The API server (`popgen serve`) is a research tool with no authentication.
  It binds to `127.0.0.1` by default; do not expose it on a public network.
- Scenarios with an LLM provider send agent context to that provider. Keep API
  keys such as `OLLAMA_API_KEY` in your environment, never in scenario files.

## Disclosure

We follow coordinated disclosure: a report is received privately, we investigate and
prepare a fix, the fix lands with a GitHub security advisory, and details are made
public after users have had time to update.
