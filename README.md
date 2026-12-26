![bio-ferment-adaptive](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/bio-ferment-adaptive/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/bio-ferment-adaptive/actions/workflows/tests.yml)

One sourdough takes a day, one kombucha two weeks, and five tasters give five different scores. This logbook makes the most of every batch. You enter the scores, it proposes the next recipe: flour mix, water, temperature and time. It respects shares that must sum to 100 %, several jars at once, and tasters who are not always there.

**[Open the logbook in the browser](https://lunganlungpg.github.io/bio-ferment-adaptive/)** · [Maths](docs/methods.md)

![Hidden taste, what 24 batches say about it, and a comparison of strategies](assets/recipes.svg)

Left: the hidden taste of a pretend kitchen. Middle: what the logbook knows after 24 batches (points) and its recommendation (star).

## Quick start

```bash
git clone https://github.com/lunganlungpg/bio-ferment-adaptive
cd bio-ferment-adaptive
pip install -e ".[dev]"
pytest
ferment next examples/sourdough.yaml my_log.csv --jars 2 --add   # proposes two batches, writes them down
# bake, taste, fill in the scores in my_log.csv, repeat
ferment best examples/sourdough.yaml my_log.csv
```

```python
import fermentdoe as F

space = F.Space(
    shares={"white": (0.3, 1.0), "whole wheat": (0.0, 0.6), "rye": (0.0, 0.4)},
    process={"water %": (60, 85), "temperature C": (20, 30), "hours": (4, 16)},
    steps={"white": 0.05, "whole wheat": 0.05, "rye": 0.05, "water %": 1, "temperature C": 1, "hours": 0.5},
)
kitchen = F.Kitchen(space, seed=4)  # replace it by your own kitchen
recipes, scores = [], []
for _ in range(8):  # eight rounds with three jars
    for x in F.suggest(space, recipes, scores, jars=3, rng=len(recipes)):
        recipes.append(x)
        scores.append(kitchen.serve(x))
recipe, expected, sd = F.best(space, recipes, scores)
print(dict(zip(space.names, recipe.round(2).tolist())))
print(f"expected {expected:.1f} ± {sd:.1f}, truth {kitchen.taste(recipe)[0]:.1f}, best possible {kitchen.best_value:.1f}")
```

## What came out

200 pretend kitchens with six settings, five tasters, 24 batches. *Lost*: how many points (scale 1 to 9) the final recipe is below the best possible one. *On the way*: mean true taste of the 24 batches, which somebody has to eat.

| Strategy | Lost | Worst tenth | On the way |
| --- | ---: | ---: | ---: |
| **This logbook** | **0.42** | 0.83 | 6.3 |
| Thompson sampling | 0.44 | 0.82 | 5.6 |
| All 24 planned in advance, smooth model | 0.49 | 1.02 | 3.8 |
| Moving simplex (Nelder–Mead) | 0.61 | 1.23 | 6.4 |
| Random recipes, take the best | 0.88 | 1.59 | 4.5 |
| All 24 planned in advance, quadratic model | 0.92 | 1.63 | 3.8 |
| One thing at a time | 1.08 | 1.92 | 6.2 |

- **One thing at a time is the worst habit.** It gets stuck early, and more batches hardly help: 1.16 points lost after 12 batches, 1.04 after 36.
- **The model matters more than the order.** A plan made in advance and read by a smooth model is almost as good as adapting after each batch. Adapting pays on the way: the batches taste 2.5 points better.
- **Several jars at once cost nothing.** Six jars in four rounds end where one jar in 24 rounds ends (0.43 against 0.42). With a two-week ferment that is two months instead of a year.
- **Thompson sampling is not needed for that.** It is as good in the end, but its batches taste worse. Only with 36 batches was it slightly ahead, within the margin of error.
- **The first batches come from the middle of the region, not from its corners.** Corners rarely taste good, and somebody has to eat them.
- **Three tasters are enough to start.** One taster loses 0.69 points, three 0.44, ten 0.36.
- **Know who tasted.** If different people come each time, removing their habits helps (0.53 against 0.60). Treating the scores as mere order did not (0.62).

```mermaid
flowchart LR
  L[Limits of the recipe] --> S[Next recipe]
  S --> J[Jars] --> T[Tasting, 1 to 9]
  T --> B[(Logbook)]
  B --> H[Remove habits of tasters] --> M[Smooth model, 128 guesses]
  M --> S
  M --> R[Best recipe and its map]
```

## Limits

- **It knows taste, not food safety.** Choose limits that are safe for your ferment.
- The numbers come from pretend kitchens, not from real bread. Real tastes may have sharper edges.
- One goal: the mean score. It does not look for the recipe that everybody accepts.
- Made for 2 to 8 settings and up to about 60 batches.

## References

- Cornell, J. A. (2002). *Experiments with Mixtures*, 3rd ed. Wiley.
- Nelder, J. A. and Mead, R. (1965). A simplex method for function minimization. *Computer Journal* 7, 308–313.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Russo, D. et al. (2018). A tutorial on Thompson sampling. *Foundations and Trends in Machine Learning* 11, 1–96.
- Scheffé, H. (1958). Experiments with mixtures. *Journal of the Royal Statistical Society B* 20, 344–360.
- Srinivas, N., Krause, A., Kakade, S. M. and Seeger, M. (2010). Gaussian process optimization in the bandit setting. *Proceedings of ICML*, 1015–1022.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
