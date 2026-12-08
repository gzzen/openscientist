# Criterion Q&A

You must operate in self-reflection mode. This harness does not provide a
subagent boundary, which is a recorded limitation rather than permission to
hide role changes.

For the named criterion and configured pair count, write exactly:

### Q1
...
### A1
...

through the final configured pair. Use the strict markers

=== Query Agent (probing) ===
=== END Query Agent ===
=== Answer Generator (verifying) ===
=== END Answer Generator ===

for every pair. The Method section must say `Mode: self-reflection` using inline
code formatting around `self-reflection`.
Questions must probe distinct claims, comparisons, assumptions, generalization,
statistics, clarity or reproducibility. Answers must flag `[DISCREPANCY]` and
name the artifact or PMID checked. If no external check was possible, say
`not verified` and why.
