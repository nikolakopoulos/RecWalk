# From the paper to the implementation

Equations and algorithms refer to [RecWalk, WSDM 2019](https://nikolako.net/papers/ACM_WSDM2019_RecWalk.pdf#page=3). The implementation accepts a fitted item model. The Yahoo experiment uses the original SLIM weights, so reproducing the example does not require solving the regression problems in Equation 8.

| Question | Paper | Implementation |
| --- | --- | --- |
| How does the walker move between users and items? | Equations 4–6 | [`fit` and `normalize_rows`](../src/RecWalk.jl) |
| How do we turn item weights into probabilities? | Equation 7 | [`item_transition`](../src/RecWalk.jl) |
| What score does an item receive after exactly $K$ steps? | Equation 9, Algorithm 2 | [`kstep`](../src/RecWalk.jl) |
| What score does it receive with restarts? | Equation 10, Algorithm 3 | [`pagerank`](../src/RecWalk.jl) |
| How can we share the sparse traversal across requests? | Equation 9 | [Batch `kstep`](../src/batch.jl) |
| How can we reuse one factorization for many users? | Equation 10 | [`PageRankSolver`](../src/pagerank.jl) |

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

## K-step scoring in blocks

For a derivation, a worked example of the traversal cost and the PageRank memory comparison, see [*Efficient batch scoring in RecWalk*](../output/pdf/recwalk-optimizations.pdf) ([LaTeX source](recwalk-optimizations.tex)).

Each requested user starts a separate walk on the same graph. For a block of up to eight users, let $X_t$ hold the row distributions at time $t$. The [batch method](../src/batch.jl) uses the same recurrence $X_{t+1}=X_tP$. It stores the block's probabilities for each node in adjacent memory locations, so one traversal of an incoming edge updates the entire block.

1. At step zero every item probability is zero. For positive lengths, a sparse transpose provides outgoing edges. The first step reads the starting user's row. The second step follows outgoing edges only from nodes reached by the first step.
2. For intermediate steps, visit all stored edges in the original matrix, accumulating each destination from its sources in order. This retains paths through users and items outside the candidate list.
3. For $K\geq 3$, a query for item $i$ needs only column $n+i$ of $P$ on the final step. Its score for request $j$ is $X_{K-1}[j,:]P[:,n+i]$. With no candidate matrix, evaluate every item column. Shorter walks already have the required scores after initialization.

The method processes requests in their original order within each block. Worker tasks write disjoint output columns and reuse their own buffers. For $q$ requests with $r$ candidates each, returned scores require $qr$ doubles. The traversal uses a shared sparse transpose and at most two $8\times(n+m)$ buffers per active task. Use the scalar API for a single request when the extra transpose would be expensive.

## Reusable PageRank solves

For repeated queries at the same continuation probability, [`PageRankSolver`](../src/pagerank.jl) eliminates the diagonal user block of $I-\eta P$. With subscripts $U$ and $I$ denoting the user and item blocks, define

$$
B=(I_n-\eta P_{UU})^{-1}\eta P_{UI},
\qquad S=I_m-\eta(P_{II}+P_{IU}B).
$$

The columns of $X$ hold the item scores for all users. Solve $S^\top X=(1-\eta)B^\top$ by factoring $S$ once. The inverse in $B$ is just row scaling. The implementation never forms the full inverse of $I-\eta P$.

The constructor accumulates $P_{IU}B$ directly into the factorization buffer, one sparse outer product per user. It stores the factors and the sparse columns of $(1-\eta)B^\top$. No dense matrix of all users' right-hand sides is needed. All-item queries solve directly in the output array. Candidate queries solve for all items in blocks and retain the requested rows for each user. Filtering earlier would change the linear system.

The dense factorization needs $O(m^2)$ storage and $O(m^3)$ arithmetic. A candidate query for $q$ users with $r$ candidates per user and block size $b$ needs another $m\min(b,q)+rq$ doubles for the solve buffer and result. On Yahoo the dense factors occupy about 84 MiB. A block of 256 users needs 6.47 MiB of right-hand sides, compared with 184.6 MiB for all 7,307 users at once.

Choose the sparse per-user `pagerank` function for large catalogs. The [batch tests](../test/batch.jl) compare both solvers against small dense references. The [integration tests](../test/integration/yahoo.jl) check the Yahoo rankings.

## Evaluating a held-out item

Place the target first in `candidates`. For a score vector $s$, its rank is the number of candidates with score at least $s_{\rm target}$. This puts ties ahead of the target. At cutoff $N$, a target at rank $r\leq N$ contributes $1$ to HR, $1/r$ to ARHR and $1/\log_2(1+r)$ to NDCG. Lower-ranked targets contribute zero. Report the mean over users.

All methods use the same Yahoo candidate set, one target and 99 alternatives per user. Changing the sampled alternatives changes the ranking problem.
