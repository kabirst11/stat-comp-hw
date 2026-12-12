Questions
1. Addition works component by component, with \((0,0)\) as zero and \((1,0)\) as one. If you multiply \((a,u),(b,v),(c,w)\), either grouping gives
   \[
   (abc,\;bc\,u+ac\,v+ab\,w)
   \]
   because the scalars commute. That gives associativity. Expanding a product over a sum gives distributivity, and multiplying by \((0,0)\) gives \((0,0)\).
2. Use Zero and One for the identities, and Plus and Times for the operations. The semiring laws tell us which trees represent the same expression. For example, Plus(x, Zero`)` represents the same element as x.
3. Fix the variable values and call the evaluator \(E\). Its definition gives
   \[
   E(0)=0,\qquad E(1)=1,\qquad E(p+q)=E(p)+E(q),\qquad E(pq)=E(p)E(q).
   \]
   So \(E\) is a semiring homomorphism.
4. symbolicD1 puts the same two expressions that deriv returns into a dual number. At a variable \(y\), evaluating that dual number gives \((E(y),\delta_{xy})\), just like forwardAD1. The constant cases match too. For sums and products, the two results agree by induction because evaluation preserves addition and multiplication.
5. The zero is \((0,0_E)\), the one is \((1,0_E)\), and addition is componentwise. Multiplying \((a,u)\) and \((b,v)\) gives \((ab,b\cdot u+a\cdot v)\). Over a commutative base, both groupings of three factors give the same tangent \((bc)\cdot u+(ac)\cdot v+(ab)\cdot w\). The semimodule laws give distributivity and make \((0,0_E)\) absorb multiplication.
6. Add and scale functions one output at a time. The zero function returns zero at every input. Each law holds because it holds for the scalar values at each input. A sparse dictionary works the same way if a missing key means zero, so the empty dictionary gives the zero function.
7. Use the semiring’s addition and zero, and define scalar multiplication by \(s\cdot x=sx\). For instance, \(s\cdot(t\cdot x)=s(tx)=(st)x\) by associativity. The remaining rules follow from distributivity and the laws for zero and one.
8. Add the maps pointwise and use the zero map as the identity. If addition in the target commutes, you can rearrange
   \[
   (f+g)(x+y)=f(x)+f(y)+g(x)+g(y)
   \]
   into \((f+g)(x)+(f+g)(y)\), so the sum is still additive. For scalar multiplication over a commutative base, \((sf)(tx)=stf(x)=t(sf)(x)\), so the scaled map still respects scalar multiplication.