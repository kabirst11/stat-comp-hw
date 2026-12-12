# Streams — Test Results

Run tests from the directory containing `exercises.py` and `test_streams.py`.

```sh
python -m unittest -v test_streams
```

| Test method | What it verifies |
|---|---|
| `test_constructors_and_reuse` | A finite stream can be traversed twice, infinite constructors produce the expected prefixes, and empty streams are recognized. |
| `test_basic_operations` | Element access, mapping, filtering, masking, and zipping produce the expected values. |
| `test_stream_slicing` | Slicing, grouping, interleaving, overlapping and gapped windows, differences, and cumulative sums work on finite inputs. |
| `test_folds_and_scans` | Folds and scans produce the expected totals and intermediate values; the test also checks bounded collection, combined folds, saved state, and the empty-input error for `fold1`. |
| `test_numeric` | Raw and Euler-improved series meet their error bounds, itegration and both differential-equation solvers produce the expected initial values. |
| `test_pairs_and_series` | Merge and pair ordering, convolution, shuffle products, reciprocal coefficients, and Bernoulli sum probabilities match known examples. |
| `test_stats` | Seeded samples are within the expected bounds, the rejection sample favors larger values, MCMC states are finite, and the smoother recovers the slope. |
| `test_files` | Reading, searching, counting, console output, and file output work on a temporary three-line file. |
| `test_delayed_feedback` | Requesting only the initial value makes zero derivative calls. Advancing 2,000 steps makes exactly 2,000 calls, and a fresh traversal restarts at the initial value. |
| `test_pairs_finite_and_duplicates` | Empty inputs, unequal lengths, negative values, and duplicates agree with a directly sorted Cartesian product on two successive traversals. |
| `test_grep_output_options` | Filename and line-number switches produce the expected text both on disk and on the console. |
| `test_normal_posterior` | The seeded posterior sample has mean and variance close to the exact Normal–Normal values. |
| `test_socket` | The client sends `hi` and `bye` to a local one-shot server and receives `<echo>hi</echo>` and `<echo>bye</echo>` in order. |

