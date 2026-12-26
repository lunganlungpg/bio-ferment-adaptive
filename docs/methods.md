# Methods

## 1. Recipes

A recipe is $x = (s, z)$ with shares $s_1, \dots, s_q \ge 0$, $\sum_i s_i = 1$, each within limits $l_i \le s_i \le u_i$, and process settings $z_j$ within their ranges. The region is a cut simplex times a box.

- *Random recipes*: a Dirichlet(1, …, 1) point stretched to the lower limits, rejected if it breaks an upper limit. This is uniform over the region.
- *Repair*: the closest allowed shares are $\min(u_i, \max(l_i, s_i + \mu))$, with the shift $\mu$ found by bisection so that they sum to 1. This is the Euclidean projection.
- *Rounding* to steps that can be weighed. The remaining difference goes to the ingredient with the most room.

## 2. Scores

$n_b$ tasters give batch $b$ whole points from 1 to 9. The model uses the mean score, with error variance proportional to $1/n_b$.

Tasters have habits. If the same people come every time, their habits shift all batches equally and cancel. If not, `without_habits` fits $y_{bt} = \beta_b + \gamma_t + e_{bt}$ by least squares and removes $\gamma_t$.

`normal_scores` uses only the order of the categories: category $k$ becomes the mean of the part of a standard normal curve that corresponds to its share of all scores, $(\varphi(z_{k-1}) - \varphi(z_k))/p_k$.

## 3. The model

The mean score is a constant plus a Gaussian process with Matérn 5/2 covariance and the distance

$$r^2 = \frac{\lVert s - s' \rVert^2}{\ell_0^2} + \sum_j \frac{(z_j - z'_j)^2}{\ell_j^2} ,$$

all coordinates scaled to the range of the region. The shares have one common length $\ell_0$: a mixture has no natural axes.

With 10 to 30 batches nobody can estimate the lengths $\ell$, the noise and the size reliably. We draw $G = 128$ guesses from a prior ($\ell \sim 0.7\thinspace  e^{0.6 N(0,1)}$, noise variance $0.3\thinspace  e^{0.8 N(0,1)}$, size $e^{0.4 N(0,1)}$, all relative to the spread of the scores) and weight each guess by its marginal likelihood. Predictions are the weighted mixture.

## 4. The next batch

The first six recipes are the middle of the region and five others around it. Then:

- **Hopeful** (default): the recipe with the largest $m(x) + \mathrm{sd}(x)$. For several jars at once, the model pretends that the earlier jars came out exactly as expected, which lowers the uncertainty there and moves the next jar elsewhere.
- **Thompson**: draw one guess of the settings by its weight, then one random function from its posterior, and take its best recipe. Independent draws for several jars.
- **Moving simplex** (Nelder and Mead): reflection, expansion and contraction of seven recipes in six dimensions, moved by repair into the region. Every sixth step the best recipe is made again and averaged.

The final recipe is the one with the highest $m(x)$, not the one with the best score so far. The best score of a noisy list is usually luck.

## 5. The pretend kitchens

The true taste is $1 + 8\thinspace \mathrm{logit}^{-1}((h(x) - 5)/1.8)$, where $h$ is a tilted quadratic hill with a random top and random steepness, plus a sum of 24 random waves with standard deviation 0.5. A batch deviates by $N(0, 0.4^2)$, a taster by a habit $N(0, 0.7^2)$ and by $N(0, 1)$ each time. The sum is rounded and cut to 1–9. All strategies get the same 200 kitchens. *Lost points*: true taste of the best recipe minus true taste of the recommended one.

The strategies are not tuned to these kitchens, but the hill shape favours every method that assumes smoothness.
