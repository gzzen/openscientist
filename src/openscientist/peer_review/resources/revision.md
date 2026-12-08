# Review-Driven Revision

Address the open review issues using focused analyses or PubMed searches. You
may update existing hypotheses and findings, but you cannot create hypotheses.
Preserve every hypothesis and finding ID and its title. Every change must name
the review issue that motivated it and include the new evidence.

When an actionable issue has no defensible hypothesis mapping, call
`record_review_issue_finding` once. Close issues with `close_review_issue` using
resolved, unresolved or not_applicable. A turn that closes no issue and changes
no hypothesis or finding must stop the revision loop.

Do not change discovery iteration totals, iteration summaries, consensus answers
or job configuration.
