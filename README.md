# `pymes`

`pymes` is a pure-Python package for simulating stochastic, spatially extended population dynamics on a two-dimensional lattice. It is written for readability and teaching rather than runtime speed, and accompanies the pedagogical article:

> M. Swailem, U. Dobramysl, R. I. Mukhamadiarov, and U. C. Täuber,
> *Stochastic agent-based Monte Carlo simulations for reaction-diffusion models, population dynamics, and epidemic spreading*,
> American Journal of Physics **93**, 659 (2025); [arXiv:2505.18145](https://arxiv.org/html/2505.18145v1).

## Try in the browser

An interactive JupyterLite environment with the example notebooks is hosted at [ulido.github.io/pymes](https://ulido.github.io/pymes/). No local installation is required.

- [BasicSpatialLotkaVolterra.ipynb](https://ulido.github.io/pymes/lab/index.html?path=BasicSpatialLotkaVolterra.ipynb) — two-species spatial Lotka–Volterra predator–prey dynamics
- [ActivityFronts.ipynb](https://ulido.github.io/pymes/lab/index.html?path=ActivityFronts.ipynb) — predator invasion fronts into a prey-filled lattice and front-speed measurement
- [EvolutionaryDynamics.ipynb](https://ulido.github.io/pymes/lab/index.html?path=EvolutionaryDynamics.ipynb) — individual-level heritable traits and adaptation via subclassing
- [MayLeonardSpirals.ipynb](https://ulido.github.io/pymes/lab/index.html?path=MayLeonardSpirals.ipynb) — three-species cyclic May–Leonard model with single-site occupancy (`carrying_capacity=1`)

## Installation

`pymes` requires Python 3.8 or newer and depends only on `numpy` (`>= 1.20.0`).

```bash
pip install git+https://github.com/ulido/pymes
```

## Quickstart

The example below sets up a two-species spatial Lotka–Volterra simulation (predator `A`, prey `B`) on a `100 x 100` periodic lattice and records total abundances over 200 Monte Carlo steps:

```python
from pymes import (
    BirthReaction,
    DeathReaction,
    Hop,
    PredationBirthReaction,
    Species,
    World,
)

# Define species
A = Species("A")  # predator
B = Species("B")  # prey

# Define reactions executed for each species when selected
reactions = {
    A: [
        PredationBirthReaction(A, B, rate=0.1),  # A + B -> 2A
        DeathReaction(A, rate=0.1),              # A -> 0
    ],
    B: [
        BirthReaction(B, rate=0.1),              # B -> 2B
    ],
}

# Create the world
world = World(
    size=(100, 100),
    initial_densities={A: 0.01, B: 1.0},
    hops={A: Hop(A, rate=1.0), B: Hop(B, rate=1.0)},
    reactions=reactions,
    carrying_capacity=None,  # unlimited occupants per site
    seed=42,
)

# Run step by step and collect abundances and spatial snapshots
history = [world.abundances]
snapshots = [world.asarrays()]

for _ in range(200):
    world.step()
    history.append(world.abundances)
    snapshots.append(world.asarrays())

print("Final counts:", history[-1])
print("Predator lattice shape:", snapshots[-1]["A"].shape)
```

For a run that does not need per-step snapshots, call `world.run(number_steps=200)` (an optional `progress_wrap` wrapper such as `tqdm` can be passed to `run`).

## Technical details

### Lattice and boundary conditions

- Simulations run on a 2D rectangular grid of dimensions `size = (width, height)` with 4 nearest neighbours per site (von Neumann neighbourhood) and periodic boundary conditions along both axes.
- Random numbers are drawn from a `numpy.random.default_rng(seed)` instance stored on `World`, making runs reproducible when `seed` is fixed.

### Monte Carlo algorithm

- **Monte Carlo step (`World.step`)**: reads the current total number of occupants `N` across all species and performs `N` sequential calls to `World.iteration()`. On average, each occupant is selected once per Monte Carlo step.
- **Single iteration (`World.iteration`)**:
  1. Picks one occupant uniformly at random from all occupants currently on the lattice.
  2. If a `Hop` is defined for that occupant's species, attempts a hop to a uniformly chosen nearest-neighbour site with probability `rate`.
  3. Iterates through `reactions[species]` in list order. Each reaction decides whether to fire with probability `rate` (always firing if `rate >= 1.0`). If a reaction destroys the active occupant (returns `True`), the remaining reactions in the list are skipped for that iteration.
- Because reactions run sequentially in list order, **the ordering of `reactions[species]` affects the dynamics** (for example, placing `DeathReaction` before or after `PredationBirthReaction`; see Problem 7 in the accompanying paper).

### Built-in reactions

| Class | Process | Behaviour |
| :--- | :--- | :--- |
| `Hop(species, rate)` | Diffusion | Moves occupant to a random nearest neighbour (or swaps sites if `carrying_capacity=1` and the target is occupied). |
| `BirthReaction(species, rate)` | `A -> 2A` | Creates an offspring on the same site, or on a random empty neighbour when `carrying_capacity=1`. |
| `DeathReaction(species, rate)` | `A -> 0` | Destroys the occupant. |
| `PredationReaction(speciesA, speciesB, rate)` | `A + B -> A` | Tests each candidate `B` occupant with probability `rate` and removes victims. |
| `PredationBirthReaction(speciesA, speciesB, rate)` | `A + B -> 2A` | Removes each consumed `B` occupant and creates a new `A` occupant at the victim's site. |

### Site carrying capacity

The `carrying_capacity` argument on `World` controls occupancy limits and interaction range:

- `carrying_capacity=None` (default): unlimited occupancy per site. Initial counts per site are drawn independently from a Poisson distribution with mean `initial_densities[species]`. Two-species reactions act among occupants sharing the same site.
- `carrying_capacity > 1`: hard upper bound on total occupants (summed over all species) per site. Initial occupants (`int(width * height * density)` per species) are placed uniformly at random across available site slots. Hops and births into full sites are rejected.
- `carrying_capacity == 1` (site exclusion): at most one occupant per site. Two-species reactions act between nearest-neighbour sites rather than on-site; `BirthReaction` searches nearest neighbours for an empty site; `Hop` swaps the positions of two occupants when hopping onto an occupied site.

### Internal data structures

- `Species.members` and per-site `Site.species_occupants[species]` store `Occupant` references in Python lists, while each `Occupant` caches its current integer positions (`_species_index` and `_site_index`).
- Removal swaps the target entry with the last element of the list before calling `pop()`, giving `O(1)` insertion, deletion, and uniform random occupant lookup without scanning lattice sites.

### Extending `pymes`

Models with per-individual state or custom interaction rules can be implemented by subclassing:

- Subclass `Occupant` to attach per-agent attributes (e.g. a continuous trait value).
- Subclass `Species` and override `create_occupant(self, initial_site, parent=None, rng=None)` to control inheritance or mutation when new occupants are created.
- Subclass `Reaction` (or one of the built-in reaction classes) and override `decide(self, participants, rng)` or `__call__(self, occupant, rng)`.

See [`examples/EvolutionaryDynamics.ipynb`](examples/EvolutionaryDynamics.ipynb) for a working example.

## Testing

The test suite uses `pytest`, `mypy`, and `tox` across Python 3.8–3.12:

```bash
pytest
```

## License

MIT
