# White paper

[`whitepaper.pdf`](whitepaper.pdf) is a seven-page summary of the first version of the
project (v1, November 2026): its environment, policy and training, the zero-shot fleet-size
results of the run `wild-universe-731`, how they were measured, and their limitations. It
describes that version, not the code in this tree.

The version's code, tests, checkpoints and docs are not in the tree. They are in git history
at commit
[6e9aeb25](https://github.com/AvesNova/boost-and-broadside/tree/6e9aeb25f2e3e610684bff84e6edf48b4282f3be),
tag `v1-final`. The files the paper's last page names (`docs/evaluation.md`,
`docs/architecture.md` and so on) are the ones at that commit. Its numbers were typed in from
them and checked against them on 2026-11-23.

- `whitepaper.html` is the source, and `assets/` holds every figure and replay frame it uses.
- `build.js` renders the PDF with headless Chromium (needs the `playwright` package):

  ```bash
  node docs/portfolio/build.js
  ```

  The committed PDF has no email address. `CONTACT_EMAIL` adds one to the byline and
  `OUT` writes the result elsewhere, for a copy to send with an application.
