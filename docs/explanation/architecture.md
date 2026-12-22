---
covers: [src/bnb/contract.py, src/bnb/game/__init__.py, src/bnb/model/agent.py]
reviewed: 2026-12-21
---

# Architecture

The code is one game and the tools around it: a scripted opponent, a policy network, a
trainer, an evaluation runner and a viewer. Every tool plays the same game through the same
functions. This page names the parts, shows what imports what, and follows the data that
passes between them. The shared types are in `src/bnb/contract.py`; start there.

## The parts

| Module | What it is |
|---|---|
| `bnb.contract` | the types that cross a package boundary, and the action helpers |
| `bnb.game` | the game: the deal, the tick, the observation, the ship card |
| `bnb.scripted` | the scripted opponent, and a much weaker chaser |
| `bnb.model` | the policy network, and how a network acts in the game |
| `bnb.learn`, `bnb.train` | the learner (rollout, rewards, returns, the update, the league) and the trainer's command |
| `bnb.exploit` | training a fresh learner against one frozen target |
| `bnb.eval` | evaluation: the runner, the store of games, the ratings |
| `bnb.experiment`, `bnb.runcodes` | experiments of arms and seeds, and the codes that name a run |
| `bnb.sandbox`, `bnb.tool` | the flight sandbox on the real game step, and the local web tool that flies it and charts ship tuning |
| `bnb.view` | the viewer: the live window and the videos |
| `bnb.wandb_log`, `bnb.wandb_views` | logging a training run to W&B |

Each name links to the module's page in the [reference](../reference/index.md).

## What depends on what

The table is read from the import statements of each module's source at build time, test
code left out. The third column holds imports made inside a function, which load only when
that function runs.

<!-- generated: package-imports -->

It shows how the code is layered.

- `bnb.contract` imports none of the others. The game, both kinds of agent, the learner
  and the evaluation import it. It holds the types that cross a package boundary, so a
  change to a name or a shape there is a change to every package.
- `bnb.game` imports only the contract. The game does not know who plays it.
- `bnb.scripted` and `bnb.model` are the two kinds of agent. Both import the game, and
  neither imports the trainer or the evaluation.

## The data between the parts

A few types carry everything. Sizes are written the same way everywhere: `E` environments,
`N` ship slots for both teams together, `K` bullet slots per ship, `F` fields. The batch
axis is first and features are last.

- **`bnb.contract.State`** is the whole game: every ship, every bullet, the fields, the
  tick count. [The game: state and tick](game-tick.md) describes it.
- **An action** is a long tensor of shape `(E, N, 3)`: a stick index, a power index and a
  fire index for every ship slot. A network chooses one joint index per ship instead;
  `bnb.contract.split_joint` and `bnb.contract.join_action` convert between the two.
- **`bnb.contract.StepOut`** is what happened in one tick: damage, deaths, whether the
  game ended and who won, and each bullet's outcome.
- **`bnb.contract.Obs`** is one team's view of a state.
  [Observations and actions](observations-and-actions.md) describes it.

`bnb.contract.Constants` rides inside the state. It holds the ship constants of a run
and is read by name. A value that is equal for every ship is a Python number, so a compiled
graph folds it in. A value that differs by ship type is a row of one shared table, read
through each slot's type.

## One tick, for every caller

A tick has two halves. In the first, each agent turns what it may see into an action. In
the second, `bnb.game.tick` draws the tick's noise and calls `bnb.game.step`, which
returns the next state and a `StepOut`.

The game half is the same call everywhere: the trainer's rollout
(`bnb.learn.rollout.advance`), the evaluation runner (`bnb.eval.runner`), the flight
sandbox (`bnb.sandbox.world.World`) and the viewer's match (`bnb.view.match.Match`) all
call `bnb.game.tick`. A change to a rule therefore reaches training, rating and the
viewer at once.

The agent half has two forms.

- The scripted opponent reads the state. `bnb.scripted.act` takes the state and a team
  and returns that team's actions. It builds its own view of the enemies from the state's
  fog record, so it uses no more than its team's observation carries
  ([The scripted opponent](scripted-opponent.md)).
- A network reads an `Obs`. `bnb.game.observe` builds one team's view,
  `bnb.model.agent.agent_step` runs the policy on it and samples a joint action.
  The trainer's live policy, the league's networks and the evaluation runner's seats all
  act through that one function, so a network plays in evaluation as it played in training.

The example deals one small game, lets the scripted opponent fly both teams for three
ticks, and builds team 0's observation.

<!-- runnable -->
```python
import torch

from bnb import game, scripted

config = game.GameConfig()
generator = torch.Generator().manual_seed(0)
state = game.reset(config, 1, torch.tensor([[2, 2]]), generator, "cpu")
yardstick = scripted.ScriptedConfig()
for _ in range(3):
    uniforms = scripted.draw_uniforms(1, 4, generator, "cpu")
    action = scripted.act(yardstick, state, None, None, uniforms)
    state, out = game.tick(config, state, action, generator)
view = game.observe(config, state, 0)
print(state.tick.tolist(), out.done.tolist(), tuple(view.ship.shape))
```

## Nothing resets itself

`bnb.game.step` never starts a new game. When `StepOut.done` is set, the returned state
is the final state of that episode. The caller deals fresh games with `bnb.game.deal`
and swaps them in with `bnb.game.take_deal`. This keeps the step a pure function of
tensors, and it lets the trainer draw the deals of a whole segment at once
([Learning](learning.md)).

## Eager code that also compiles

The game, the scripted opponent and the model are plain PyTorch that runs eagerly on a CPU.
The trainer and the evaluation compile the same functions on a GPU.
`bnb.contract.compile_graph` takes a mode. `"static"` specialises a graph to the sizes of
a training run and raises on a second compile (`bnb.contract.StaticGraph`). `"dynamic"`
compiles once for every size, for evaluation across team sizes
(`bnb.contract.compile_dynamic`). [Performance and compilation](../lessons/performance.md)
records what was tried on the way.
