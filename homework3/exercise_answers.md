# Streams — Exercise Answers

## Stream interface and folds

A `Stream` stores a function that creates an iterator. Each time a pure stream is traversed, it starts from the beginning. For example, calling `take(integers_from(4), 3)` gives `[4, 5, 6]`. A stream built with `from_seq` can also be traversed twice, even if its input was a one-use generator, because `from_seq` saves the finite input in a tuple.

fold returns a final result, can yields each intermediate result. For example, applying a multiplication `Fold1` to `[2, 3, 4]` gives `24`, and the corresponding `scan1` produces `[2, 6, 24]`. 
### Puzzle 1

`take(s, n)` can be expressed as `fold(collect(n), s)`. The `collect` fold starts with an empty list, appends one element at a time, and returns `Reduced` as soon as the list reaches length `n`.

```python
def collect(n):
    if n < 0:
        raise ValueError("n must be >= 0")

    def step(values, x):
        values.append(x)
        if len(values) == n:
            return Reduced(values)
        return values

    def init():
        return Reduced([]) if n == 0 else []

    return Fold(lambda x: x, step, init, list)
```

The zero case belongs in `init`. If the fold waited until `step` to check for zero, it would already have requested an element. With this implementation, `take(repeat(8), 0)` returns `[]` immediately, and `take(repeat(8), 3)` reads exactly three values.

## Estimating π/4 and ln(2)

The original partial sums alternate above and below their limits. Applying Euler’s transformation once gives a closer estimate using three consecutive partial sums at a time.

| Series | First four original partial sums | First four Euler-improved estimates |
|---|---|---|
| π/4 | 1.000000, 0.666667, 0.866667, 0.723810 | 0.791667, 0.783333, 0.786310, 0.784921 |
| ln(2) | 1.000000, 0.500000, 0.833333, 0.583333 | 0.700000, 0.690476, 0.694444, 0.692424 |

To compare repeated improvements, `euler_table` takes the first two elements at each transformation depth. The entries below are absolute errors measured against `math.pi / 4` and `math.log(2)`.

| Depth | π/4 first | π/4 second | ln(2) first | ln(2) second |
|---:|---:|---:|---:|---:|
| 0 | 2.15e-1 | 1.19e-1 | 3.07e-1 | 1.93e-1 |
| 1 | 6.27e-3 | 2.06e-3 | 6.85e-3 | 2.67e-3 |
| 2 | 1.28e-4 | 3.56e-5 | 1.30e-4 | 4.14e-5 |
| 3 | 1.68e-6 | 4.48e-7 | 1.69e-6 | 4.99e-7 |
| 4 | 1.51e-8 | 4.12e-9 | 1.55e-8 | 4.52e-9 |
| 5 | 9.64e-11 | 2.82e-11 | 1.04e-10 | 3.12e-11 |
| 6 | 3.46e-13 | 1.37e-13 | 4.59e-13 | 1.60e-13 |
| 7 | 3.77e-15 | 2.22e-16 | 7.77e-16 | 3.33e-16 |

For both series, the second element was closer at every depth tested. After seven transformations, the second π/4 estimate agreed with the floating-point reference to about `2.22e-16`. It depends on just the first 16 original partial sums because the three-element windows overlap.

For comparison, the absolute error after `N` raw terms of the π/4 series is the integral of `x^(2N) / (1 + x²)` from 0 to 1. On that interval, the denominator lies between 1 and 2, so the error lies between `1 / (4N + 2)` and `1 / (2N + 1)`. Reaching an error around `1e-14` with the raw series would take tens of trillions of terms.

## Differential equations

`integrate` emits the initial value, then updates it by adding `dt * x` for each input value `x`. A constant input of `2`, an initial value of `3`, and a step size of `0.5` give `[3, 4, 5, 6]`.

For the first-order equation `y′ = f(y)`, the derivative generator uses the latest value emitted by the integrator. The initial value is known before the first derivative is needed. With `y′ = y`, `y(0) = 1`, and `dt = 0.1`, the first three approximations are `[1, 1.1, 1.21]`. The exact value at `t = 0.2` is `exp(0.2)`, approximately `1.221403`.

For `y″ = a*y′ + b*y + c`, the state is position `y` and velocity `v`. Each Euler step computes both updates from the same old state.

```text
next_y = y + dt * v
next_v = v + dt * (a*v + b*y + c)
```

With zero acceleration, initial position `1`, initial velocity `2`, and `dt = 0.5`, the first three positions are `[1, 2, 3]`.

## Ordered pairs and products


Convolution computes coefficient `n` by summing `a[k] * b[n-k]`. The shuffle product multiplies each summand by the binomial coefficient `C(n, k)`. For inputs `[1, 2]` and `[3, 4, 5]`, convolution gives `[3, 10, 13, 10]`, and the shuffle product gives `[3, 10, 21, 30]`. At degree two, the shuffle coefficient is `1*5 + 2*2*4 = 21`.

## Power series and probability

To find the reciprocal `B` of a series `A`, the constant coefficient must satisfy `b[0] = 1 / a[0]` and every higher coefficient of `A * B` must be zero. Solving for the next unknown coefficient gives

```text
b[n] = -sum(a[k] * b[n-k] for k = 1 through n) / a[0]
```

For `A = 1 − z`, this gives `[1, 1, 1, ...]` and multiplying back by `1 − z` cancels every coefficient after the constant term.

For independent Bernoulli variables with success probabilities `0.3` and `0.4`, the generating function of their sum is `(0.7 + 0.3z)(0.6 + 0.4z)`. Convolution gives probabilities `0.42`, `0.46`, and `0.12` for sums `0`, `1`, and `2`. The middle coefficient includes both ways exactly one success can occur.
## Sampling and smoothing

The uniform and normal streams generate a draw whenever one is requested, while rejection sampling can take several tries to produce a single value. Each time, it picks an `x` uniformly from the interval and a random height between zero and the upper bound, then keeps `x` if the height falls below the density curve. For `f(x) = 2x` on `[0, 1]`, a proposal near 1 has a better chance of being accepted because there’s more room under the curve there, which fits with the distribution having a mean of `2/3`.

The Normal–Normal sampler proposes a move by adding a normal random step to its current value, then uses the change in log posterior density and a uniform draw to decide whether to accept it. If the move is rejected, the sampler stays where it is, so the same value can show up several times in a row. With a standard normal prior, unit observation variance, and data `[1, 2, 3]`, the posterior mean and variance work out to `1.5` and `0.25`. That gave me something to compare the simulation against, and after dropping the first 1,000 of 12,000 states, I got a mean of `1.491` and a variance of `0.262`.

For the smoother, I used recent points within the bandwidth to fit a line around the current `x`, giving the closer points more weight. Since the fit is centered at `x`, I can use the intercept as the smoothed value and the slope as an estimate of the derivative. The points `(1, 1), (2, 2), (3, 3)` were a simple way to check both outputs at once, since they all lie on `y = x`. With a bandwidth of `2`, the fit at the last point gave a value of `3` and a slope of `1`, as expected.

## Files and sockets

I used a three-line file containing `red apple`, `blue sky`, and `red car` to check the file operations. When `grep` starts reading from `line_from`, the file opens, and searching for `red` gives back the first and third lines along with their filenames and line numbers. Keeping those fields together means `output_grep` can decide how to display a match later, whether that’s printing just the text or writing the text and line number to another file.

For `wc`, I combined the line, word, and character counts with `tee` so they could all use the same pass through the file. I got `(3, 6, 27)` for the example above, since the text itself contains 24 characters and the newline at the end of each line adds another three.

The socket client sends one line at a time and waits for a reply before moving on, so when it sends `hi`, the next value in the stream is `<echo>hi</echo>`. I used context managers for both files and sockets so they close when the traversal ends, including when `fold` gets the values it needs and closes the iterator early.

## Puzzle 2

The empty vector works because the function returns `empty` right away, but a vector with just one element shows what goes wrong with the loop. By the time the loop starts, that element is already in the stream, so there’s nothing left to add. In R, though, `(n - 1):1` becomes `0:1`, which makes the loop run twice, first with `i = 0` and then with `i = 1`.

There’s also a problem with `s <- cons(vec[i], s)`, even when the vector has several elements and the loop bounds are fine. The `s` on the right is supposed to be the previous node, but because the tail is delayed, it can look up `s` after the assignment has already changed it. Following the tail can then bring us right back to the node we started from, and if the head is delayed too, it can pick up a later value of `i`.

To fix this, I gave each call to `prepend` its own `value` and `previous` arguments and forced both while they still referred to the intended element and node. Starting with `empty` also lets me use the same loop for every vector length, since `rev(seq_along(vec))` visits each valid index once and naturally does nothing for an empty vector.

## Takeaway

The example that made lazy evaluation click for me was `take(s, 0)`, because two versions could both return `[]`, but if one of them opens a file and reads a line before stopping, they’ve done different amounts of work. I saw the same thing in the differential-equation solver, where the starting position is already known and the derivative only needs to be calculated when someone asks for the next position.