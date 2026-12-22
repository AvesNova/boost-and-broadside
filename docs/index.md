---
covers: [README.md, src/bnb/README.md]
reviewed: 2026-12-23 00:07
---

# Boost and Broadside

Boost and Broadside is a game in which two teams of ships fight an elimination match, and
the PyTorch code that trains agents to play it. The code holds the game, a scripted
opponent, a policy trained by behaviour cloning and then by PPO against a league, an
evaluation runner that rates the results, and a viewer that shows a match in a window or
renders it to a video.

## Where to start

| If you want to | Read |
|---|---|
| install the project and run something | [Install](getting-started/install.md), then [A first run](getting-started/first-run.md) |
| do one task | [Guides](guides/index.md) |
| understand how a part works and why | [Explanation](explanation/index.md) |
| look up a function, class or constant | [Reference](reference/index.md) |
| see measured results | [Results](results/index.md) |
| change these docs or the code | [Writing docs](contributing/writing-docs.md) and [Code style](contributing/code-style.md) |

The repository's own notes sit beside the code: `src/bnb/README.md` lists the packages and
the commands, and each package has a `NOTES.md`. `toolbox/README.md` lists the scripts run
by hand.
