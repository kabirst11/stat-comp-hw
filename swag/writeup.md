- I used two stacks for the monoid version; each stack keeps a running aggregate, so when the window fills up I can combine the two totals in input order. The list and streaming versions share the same code, and the streaming version gives a result as soon as it has a full window.
- For the group version, I kept the current window in a queue with one running total. As the window moves, I use the inverse of the oldest value to remove it from the left side of the total, then combine the new value on the right.
- The monoid versions use at most 3n combine calls for n inputs, regardless of the window size. For a window of size w between 2 and n, the group version uses 2n − w combine calls and n − w inverse calls.
Exercise 1
For the average, I turn each value x into (1, x) and add the tuples component by component. That gives me the count and the sum for the window, so I divide the sum by the count. For population standard deviation, I also keep the sum of squares by using (1, x, x²). I divide the sum of squares by the count, subtract the square of the mean, and take the square root.

For linear regression, I map each point (x, y) to (1, x, y, x², xy) and add those tuples the same way. I subtract the slope times the mean x from the mean y to get the intercept. If the window has fewer than two points or every point has the same x-value, the function returns None.

Time:
I spent about 6 hours on this assignment.