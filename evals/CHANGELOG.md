# Golden set changelog

Fixes made after reviewing failures from the first generation eval (2026-12-06). Each was an error in
the eval data, not in the system, verified against the source PDF text.

- **sse-05**: the question expanded "SGC" as "Standards Governance Council for social impact assessors". The
  circular defines it as the *Social Stock Exchange Governing Council* (p.19). The system correctly
  answered "not found" for the non-existent body. Question reworded.
- **reit-01**: ambiguous. The REIT master circular has two allotment-report rules: within 7 days of allotment
  (p.94) and, for rights issues, within 15 days of issue closing (p.108, section 11). Question now says
  "rights issue".
- **pms-02**: the same deadlines (60 days, 6 months) are repeated in the inspection checklist on
  pp.183-184. The system cited those pages correctly; added them as valid evidence.
