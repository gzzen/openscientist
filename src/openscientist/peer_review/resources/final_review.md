# Final Peer Review

Synthesize the structured summary, literature, domain narrative, baseline audit
and criterion Q&A. Investigation is over: do not retrieve new evidence or invent
citations.

Write `.brain/review/final_review.md` with Summary, Strengths, Weaknesses,
Detailed comments for each criterion, Questions for authors, What this review
did not have, Decision recommendation, and Confidence.

Then call `submit_review_result` exactly once with:

- decision: accept, weak_accept, borderline, weak_reject or reject
- confidence: integer 1 through 5
- criteria_coverage: one of covered, partial or not_covered for every criterion
- issues: records with id, severity, criterion, source_artifact, evidence and
  optional hypothesis_id/finding_id

Every issue must trace to an existing review artifact. Do not introduce unknown
hypothesis or finding IDs.
