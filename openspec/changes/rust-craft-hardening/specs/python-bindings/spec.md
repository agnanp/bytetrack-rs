# Spec Delta

## Purpose

Defines fail-fast Python constructor validation for `BYTETracker` configuration thresholds.

## ADDED Requirements

### Requirement: Python BYTETracker constructor validates thresholds
`BYTETracker(track_thresh=..., match_thresh=...)` SHALL validate `track_thresh` and `match_thresh` at construction time and raise `ValueError` if either is `NaN`, infinite, or outside `[0.0, 1.0]`.

#### Scenario: Invalid Python constructor thresholds raise ValueError
- **WHEN** Python code calls `BYTETracker(track_thresh=float("nan"))`, `BYTETracker(track_thresh=-0.1)`, or `BYTETracker(match_thresh=1.5)`
- **THEN** construction raises `ValueError` immediately with a clear error message
