---
covers: [lean/model/policy.py, lean/model/temporal.py, lean/model/position.py, lean/model/value.py, lean/model/agent.py]
reviewed: 2026-12-21
---

# The model

`lean.model.Policy` is the policy and the critic for one team's view. It reads an
observation ([Observations and actions](observations-and-actions.md)) and returns, for
every ship slot, the logits of a joint action and a value. One network flies every ship of
a team, and the same network is used at every team size, because the ships are a set of
tokens. `lean.model.ModelConfig` holds every size.

## Tokens

The encoder (`lean.model.policy.Encoder`) makes tokens of these kinds.

- **A ship token** per ship slot, from the ship's row, the fog pair (`visible` and
  `since_seen`), a position code and the ship's pending action. The pending action is a
  learned row per joint action added to the first projection, with a zero row for "none"
  (`lean.model.policy.KindProjection`).
- **A field row** per field slot, from the field's features and the position code of its
  centre. Fields go to a narrower map memory. They are keys and values in attention and
  never queries.
- **The game token**, from `Obs.globals` and the position code of the arena's centre.
  `ModelConfig.game_token` sets its role. By default it is one more row of the map memory:
  every ship can attend to it, and it is never a query and has no state of its own.

The ship tokens are the trunk. Everything after the encoder updates them and only them.

## Position

Position enters twice, in two forms.

**The position code** is an input feature: the cosine and sine of the position's phase
along the directions of `lean.model.position.HEXAGONAL_ANGLES`, at each of several periods
(`lean.model.position.FourierCode`). Before coding, every position of a match is shifted
by one random offset (`lean.model.draw_position_offset`). The offset is uniform over one
coarsest period, so the phase of every scale is uniform and the network cannot memorise
absolute positions.

**The rotary angles** act inside attention on the true positions
(`lean.model.position.Rotary`). Each band rotates the query and the key by the token's
phase along two perpendicular axes, so a score between two ships depends on the difference
of their positions. The bands' periods grow by a fixed ratio from `rotary_finest` to the
first period above `rotary_reach`, which `ModelConfig.for_arena` sets from the arena's
radius. The heading enters the same way, as harmonics of the heading angle.
[Lessons: the model](../lessons/model-and-training.md#the-model) has what went wrong with
the earlier ladder.

## A block

A `lean.model.policy.Block` is one temporal sublayer followed by
`ModelConfig.spatial_per_block` spatial sublayers. Every sublayer is pre-normed and
residual.

**The spatial sublayer** (`lean.model.policy.Spatial`) is attention across the ships of
one tick. The ship tokens are the queries. The keys are the ship tokens and the map memory
together, in one softmax. A dead or absent ship and an unused field slot are masked out as
keys. The game token is always a key, so a query always has at least one. An element-wise
sigmoid gate, computed from the query token, multiplies the attention output before the
output projection. A gated MLP follows.

**The temporal sublayer** (`lean.model.temporal.Temporal`) is memory along time, per
token: a ship's token at this tick reads that same slot's past, and no other ship's. It is
Griffin's recurrent block: a causal convolution over the last `lean.model.temporal.TAPS`
ticks, then a gated linear recurrence (the RG-LRU), then a gated MLP.

So information moves between ships only in the spatial sublayers and along time only in
the temporal ones.

## The carry

The recurrent state is an explicit tensor, the carry, that the caller keeps between ticks
(`Policy.initial_carry`). For every block and token it holds the recurrent state and the
convolution's last inputs. Two rules keep it clean:

- before the first tick of an episode the token's carry is zeroed (`reset`);
- after a tick on which a row may not be attended, such as a dead ship, its carry is
  zeroed.

The convolution and the recurrence run in float32 even under bf16 autocast. The source
gives the reason: the recurrence's input scale has no precision left in bf16 when the
decay is near one.

`Policy.step` runs one tick for the rollout. `Policy.sequence` runs a whole segment for
the learner and equals that many calls of `step`: both are one code path
(`lean.model.policy.Policy._forward`{.nolink}), and over a segment the recurrence runs as
one linear scan (`lean.model.scan.linear_scan`).

## Heads

Small MLP heads read each ship's final token (`lean.model.policy.HeadGroup`).

<!-- generated: model-heads -->

`Policy.step` returns the policy and value logits. The other heads are the learner's
auxiliary heads: only `Policy.sequence` computes them, and each adds a term to the loss
([Learning](learning.md)).

- **Next state** predicts how the ship's motion changes over the next tick: its move
  against dead reckoning, its heading against a constant turn, and the plain change of its
  speed and store (`lean.model.next_state_target`).
- **Hit** predicts the outcome of the bullet the ship emits on this tick. Ghost bullets
  give it a label on every tick ([The game: state and tick](game-tick.md#the-bullet-ring)).
- **Incoming hit** and **damage** predict what hits the ship on this tick's step.
- **Seen** predicts whether the ship is in an enemy's sight after the step.

Every head is categorical, the scalar ones included. A scalar target becomes a
distribution over bins by HL-Gauss (`lean.model.hl_gauss_targets`): a Gaussian around the
value, integrated over each bin. The bins are uniform in a symlog or a linear space
(`lean.model.value.buffered_centres`), and a prediction is decoded as the expectation
over the bins (`lean.model.decode_value`). The critic has one such categorical per reward
level. Their ranges belong to the learner, not the model.

## How a network acts

`lean.model.agent.agent_step` is the one agent tick: it runs the forward pass in the
network's precision and samples a joint action from the logits by the Gumbel-max trick
(`lean.model.agent.sample_joint`).

A network other than the live policy is held as a `lean.model.agent.Network`: a weightless
template of the architecture, plus weights. A compiled graph guards on the module, so
every network of one architecture shares the template and its weights are graph inputs. A
new league member or a new checkpoint is then new data, not a new compile.

## Options

Most fields of `ModelConfig` switch on an alternative that is off by default: attention
in each ship's body frame, critics that read more than the observation, feed-forward
baselines, more auxiliary heads, a limit on which ships a ship attends to. The docstring
of `lean.model.ModelConfig` describes each.
