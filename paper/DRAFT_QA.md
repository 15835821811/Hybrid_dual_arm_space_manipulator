# English draft validation

Date: 2026-12-01. Outcome: complete first draft, compiled and visually checked.

- 15-page PDF in the supplied AA-D-26-00323 Elsevier preprint layout.
- Nine matching Markdown/LaTeX files: abstract, seven body sections and appendix.
- Four original figures from the method and saved experimental evidence, three tables, and one algorithm.
- Ten cited references. Five publisher DOI records were saved from Crossref; the remaining entries were verified against author/conference/arXiv sources.
- Framework and full-draft reviewer findings addressed, with exact prompts, input identities, raw responses and executor handoffs under `review-traces/`.
- Automated checks in `draft_check.json` verify bibliography/label consistency, file inclusion, drafting markers and key result counts.
- The LaTeX source archive was extracted into a separate directory and compiled successfully. Extracted PDF text matches the delivered PDF text exactly (SHA256 `d3e28dfa8d65a9d5d5d4310ab1a80860798ad186ad70883519ad08984ae5b8b4`).
- All 15 PDF pages inspected as rendered images; equations, saturation notation, comparison table, figures and bibliography inspected at larger scale. Text/figure overflow and bibliography wrapping were corrected. The remaining LaTeX footer-box note is 2.61 pt, with no observed text clipping.

The four-method table reports all 48 candidates from the completed six-task development benchmark. The 6,400-path dataset has 5,120 TRAIN paths and 1,280 VAL paths. The six native executions and their 160,000 integration steps are reported separately. The running 24-task independent benchmark is listed as the next main-table update in the framework and is not counted as completed evidence.

The reference template's old research content, authors, funding and declarations were excluded. The manuscript author field is `Anonymous authors` until actual authorship information is supplied.
