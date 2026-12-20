# From the paper to the implementation

Equations and algorithms refer to [RecWalk, WSDM 2019](https://nikolako.net/papers/ACM_WSDM2019_RecWalk.pdf#page=3). The implementation accepts a fitted item model. The Yahoo experiment uses the original SLIM weights, so reproducing the example does not require solving the regression problems in Equation 8.

| Question | Paper | Implementation |
| --- | --- | --- |
| How does the walker move between users and items? | Equations 4–6 | [`fit` and `normalize_rows`](../src/RecWalk.jl) |
| How do we turn item weights into probabilities? | Equation 7 | [`item_transition`](../src/RecWalk.jl) |
| What score does an item receive after exactly $K$ steps? | Equation 9, Algorithm 2 | [`kstep`](../src/RecWalk.jl) |
| What score does it receive with restarts? | Equation 10, Algorithm 3 | [`pagerank`](../src/RecWalk.jl) |
| How can we evaluate every Yahoo user with one factorization? | Implementation detail | [`yahoo_pagerank`](../examples/yahoo.jl) |

## The transition matrix

Let $R$ be an $n \times m$ interaction matrix and let $W$ be an $m \times m$ item model. Entry $W_{ij}$ is the weight from item $i$ to item $j$. Both matrices use finite nonnegative values. The paper uses binary interactions. The implementation also accepts weighted interactions.

For a matrix $A$, write $D(A)=\operatorname{diag}(A\mathbf{1})$. In the order **users first, items second**, the two components of the walk are

$$
H=\begin{bmatrix}0&D(R)^{-1}R\\D(R^\top)^{-1}R^\top&0\end{bmatrix},
\qquad
M=\begin{bmatrix}I_n&0\\0&M_I\end{bmatrix}.
$$

With probability $\alpha$ the walker crosses the user–item graph. Otherwise a user stays in place and an item follows $M_I$. Hence `fit(R, W; alpha)` builds the sparse row-stochastic matrix

$$
P=\alpha H+(1-\alpha)M,\qquad
M_I=\frac{W}{d}+\operatorname{diag}\left(\mathbf{1}-\frac{W\mathbf{1}}{d}\right),
\qquad d=\max_i\sum_j W_{ij}.
$$

A common denominator preserves the relative scale of weights between rows. Consider outgoing rows of total weight 2 and 1, with no diagonal entries. The first row spends its entire probability on neighbors. The second row keeps half its probability on the current item. Normalizing the two rows separately would lose this distinction.

**Boundary cases.** The paper assumes every row and column of $R$ is nonempty. For an isolated node the implementation assigns the missing crossing probability to a self-loop. When $W$ is entirely zero, $M_I=I_m$. The implementation accepts both endpoints of $0\leq\alpha\leq1$. At $\alpha=0$ a walk starting on a user cannot reach items. At $\alpha=1$ such a walk can reach items only on odd steps.

## Scoring one user

The paper uses row distributions. Julia stores the current distribution as a column vector and multiplies by $P^\top$.

**K-step.** Start at $x_0=e_u$, then compute $x_{k+1}=P^\top x_k$. The final $m$ entries of $x_K$ are the item scores. Each step is one sparse matrix-vector product. The working vectors use $O(n+m)$ memory and the walk takes $O(K\,\mathrm{nnz}(P))$ time.

**Personalized PageRank.** Restart at the same user with probability $1-\eta$ and otherwise follow $P$. The fixed point satisfies

$$
x=(1-\eta)e_u+\eta P^\top x,\qquad 0\leq\eta<1.
$$

In the 1-norm, each update contracts differences by at most $\eta$. The stopping test requires $\lVert x_{k+1}-x_k\rVert_1\leq (1-\eta)\,\mathrm{tol}$. Summing the remaining geometric tail bounds the error of the returned iterate by `tol` in exact arithmetic. Near $\eta=1$ convergence can take many steps. The function raises an error if it reaches `maxiter` first.

Both methods return one entry per item, in column order of $R$. Their sum may be less than one because some probability remains on users. Keep held-out targets out of $R$ and the data used to train $W$. Remove previously observed items before ranking.

## Batch PageRank in the Yahoo example

For all 7,307 users, repeatedly applying the sparse solver is expensive. The [example](../examples/yahoo.jl) eliminates the diagonal user block of $I-\eta P$. With subscripts $U$ and $I$ denoting the user and item blocks, define

$$
B=(I_n-\eta P_{UU})^{-1}\eta P_{UI},
\qquad S=I_m-\eta(P_{II}+P_{IU}B).
$$

The columns of $X$ hold the item scores for all users. Solve $S^\top X=(1-\eta)B^\top$ by factoring $S$ once. The inverse in $B$ is just row scaling. The implementation never forms the full inverse of $I-\eta P$.

For this split, $S$ is only $3312\times3312$. The batch solve needs $O(m^2+mn)$ dense storage, so large catalogs should use the sparse `pagerank` function. The [integration tests](../test/integration/yahoo.jl) compare the two implementations on a small graph and check the Yahoo rankings.

## Evaluating a held-out item

Place the target first in `candidates`. For a score vector $s$, its rank is the number of candidates with score at least $s_{\rm target}$. This puts ties ahead of the target. At cutoff $N$, a target at rank $r\leq N$ contributes $1$ to HR, $1/r$ to ARHR and $1/\log_2(1+r)$ to NDCG. Lower-ranked targets contribute zero. Report the mean over users.

All methods use the same Yahoo candidate set, one target and 99 alternatives per user. Changing the sampled alternatives changes the ranking problem.
