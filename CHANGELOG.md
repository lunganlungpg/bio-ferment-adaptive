# Changelog

## Unreleased

- The live page is easier to read and to use: darker links. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: `ferment next` proposed the same recipes again while the first ones were still fermenting. Batches without a score are now taken into account (`read_waiting`, `suggest(..., waiting=...)`).
- Fixed: a logbook saved by a spreadsheet could not be read, and a new line was glued to the last one if the file had no final line break. Shares may be written as 55%.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
