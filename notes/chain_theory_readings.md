# TC-LRIT note: readings motivated by Chain Theory

Dec 14, 2026 · @Rob

## Purpose and status

This note collects the readings of Chain Theory (October 2026, working draft, not peer-reviewed) that motivated two postulates of the TC-LRIT series: the wall-vertex reading behind the switch-wall cost 3 ln Z\_wall (TC-LRIT II, Section 7) and the galactic crossover of TC-LRIT IV. In both papers they enter as postulates, and no result there depends on the framework. The material was Section 8 and Appendix D of TC-LRIT II; it is collected here so that the paper rests only on its own postulates and on published or submitted work. What is proved is a numerical identity (ln 4 as a Bell projection) and a gauge count (108 unlined matching directions at a wall); the steps that would connect them to the wall cost are stated as open.

## 1. ln 4 is a Bell projection

**Status: no longer used.** The wall rule of TC-LRIT II contains no per-edge surcharge. The reading is kept because it would matter if a narrowed horizon requirement reopened a gap between the two walls. The reading: distilling a link projects two qudits onto their pair state, and each edge a wall triangle matches to a link the condensate holds would cost the Born weight 1/d², which is ln 4 for qubit pairs.

**What is proved.** For pairs 1–2 and 3–4 of dimension d, projecting qudits 2 and 3 onto their pair state gives

```latex
\langle\omega_d|_{23}\,|\omega_d\rangle_{12}|\omega_d\rangle_{34} = \frac{1}{d}\,|\omega_d\rangle_{14}
```

This is Eq. S1 of the α Letter, which we checked numerically for d = 2, 3 and 6. The Letter takes the Born square, 1/d², as the readout weight.

**What remains.** The identification: that matching a wall edge to a link the condensate already holds is this projection, on qubit pairs.

## 2. A wall vertex keeps the single-triangle Z

**The reading.** A shared qudit is carried as one copy per pair, and each pair has its own matching, a unitary U ⊗ Ū that leaves the pair unchanged. So nothing by itself lines up the bases of a qudit's copies. In the bulk, closure does: each closed link closes only on its matched letter pair (rule R2), and neighbouring closed triangles share links, so every copy at a vertex is lined up and the vertex carries the lattice value 6 ln(D/3). At a wall the open-side links are not closed, their copies stay unlined, and the vertex keeps its own triangle's full sum.

**What is proved: a gauge count.** Linearise the matchings in su(2) and impose zero holonomy on every closed triangle.

| Patch (7 × 7 triangulated) | Free matching directions | Vertex gauge | Unlined directions |
| --- | --- | --- | --- |
| All closed | 144 | 144 | 0 |
| Wall through the patch (36 open triangles) | — | — | 108 |

In the closed patch every matching direction is pure vertex gauge, so every copy is lined up. With a wall, 108 matching directions are not gauge: the copies on open-side links are not lined up.

**What remains.** To show that a vertex with unlined copies sums its own triangle independently at the condensate's μ, which gives Z\_wall = 1 + D + D⁶/729 at D = 7.983. Until then 3 ln Z\_wall is a postulate, not a derivation. A related open item: an independent summation at a wall vertex from Chain Theory's records, and its reconciliation with Chain Theory's Theorem 115.1.

## 3. The same mechanism in galaxies

An element's copies line up with its neighbours' only once it registers within a modular period, with probability w = 1 − e^(−D). Before that it acts as a single triangle. This gives the crossover Q = (1 − w)Q\_single + wQ\_lattice used in TC-LRIT IV. The same interpretation thus motivates the galactic crossover and the wall cost. In both papers it enters as a postulate.

## 4. Chain Theory's own Λ

Chain Theory gives its own cosmological term, Λ = 36⁻⁶³ = e^(−225.8) (its Theorem 115.1). The observed value in Planck units is e^(−279.9). The two agree only if Chain Theory's unit of length differs from the Planck length by about e²⁷. This route is independent of the wall-cost route of TC-LRIT II, which gives Λ about 10⁻⁶ of the observed value, and at present it disagrees by 54 nats. It is reported as an unresolved conflict within the framework.

**References.** Chain Theory (October 2026, working draft, not peer-reviewed) and its α Letter. Miles R., TC-LRIT II and TC-LRIT IV (submitted together).
