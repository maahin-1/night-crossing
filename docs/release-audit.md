# Local release audit

Review followed the installed ECC Security Review checklist. This pass covered the two release folders and the standalone browser server.

- Both folders contain blank or non-secret `example.env` templates and ignore patterns for local credentials, key files, generated data, and virtual environments. The allowlisted release files contain no real `.env`, Kaggle credential file, model binaries, or Git history. A filename and common credential-pattern scan returned no matches requiring removal.
- The simulation server binds to loopback and serves a fixed set of routes. The browser API limits request bodies, validates the local origin and host, and uses explicit MIME types and browser security headers. Verified that real env files, env templates, and legacy model URLs are outside the served routes.
- Verified that the replay endpoint rejects live policy selection and that malformed JSON, cross-origin POSTs, unsupported media types, and oversized requests are rejected. The included Jev mock is offline.
- The scope was local release hygiene and defensive review. A comprehensive dependency vulnerability assessment and deployment review are pending if the project is hosted.
