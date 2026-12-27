# Related Work draft (SE-TEM manuscript, REVISION_v2 §4C)

Ready to insert into the revised manuscript; cites keys already present in
`paper/refs.bib`.

## Related work

**Successor representations and the Tolman--Eichenbaum Machine.**
Successor representations encode a state by the discounted occupancy of
future states, allowing new reward or goal functions to be composed without
relearning the transition structure \cite{dayan1993successor}. The
Tolman--Eichenbaum Machine (TEM) \cite{whittington2020tem} extends this idea
to relational structure: a recurrent state integrates a walk through an
environment while a memory predicts the next observation, supporting
generalisation to novel relations composed from known paths. TEM-t
\cite{whittington2022temt} connects such models to Transformers through a
fast-weight associative memory. Our work builds directly on this blueprint
and does not claim novelty for combining recurrent relational states with
memory; instead it studies whether the recurrent operator can be made
sparse and the memory bounded without losing context-conditioned retrieval
under continual learning.

**Episodic and associative memory.** Modern Hopfield networks
\cite{hopfield1982,ramsauer2020hopfield} equate dense associative recall
with attention over stored prototypes, providing a differentiable mechanism
for pattern completion. Sparse winner-take-all allocation has long been used
to reduce interference between stored patterns. Memory-augmented neural
networks such as the Differentiable Neural Computer \cite{graves2014dnc}
learn explicit read/write controllers over an external memory. In contrast,
we study a fixed-budget prototype bank whose allocation and retrieval
policies can be swapped in controlled ablations (competitive, FIFO,
budget-matched Hebbian, cosine retrieval), explicitly testing whether the
proposed policy outperforms simpler alternatives.

**Continual learning.** Catastrophic forgetting
\cite{mccloskey1989catastrophic} motivates regularisation approaches such as
elastic weight consolidation \cite{kirkpatrick2017ewc} and replay buffers
\cite{mnih2015dqn,vitter1985reservoir}, surveyed by
\cite{delange2021continual}. We compare against budget-matched replay and
EWC at matched memory cost, and report the benchmarks where those baselines
remain stronger.

**Knowledge-graph and inductive relational reasoning.** Link prediction
models range from translational and bilinear embeddings
\cite{bordes2013transe,trouillon2016complex,sun2019rotate} to differentiable
rule learning \cite{yang2017neural,sadeghian2019drum} and inductive
graph-reasoning methods such as GraIL \cite{teru2020grail}, NBFNet
\cite{zhu2021nbfnet}, and RED-GNN \cite{zhang2022red}. Standard KGE
evaluation on fixed splits measures a different capability from
context-conditioned retrieval under continual learning, so we report
TransE/ComplEx/RotatE in a separate filtered-MRR protocol and identify
GraIL/NBFNet-class inductive baselines as specialised comparisons not yet
evaluated under our custom split.
