# ChordLab Architecture

## Current state

The browser uploads audio and polls an asynchronous job endpoint. `backend/server.py` serves local site files and manages HTTP requests, in-memory job state and scheduling. The root `server.py` launches that service. A separate, reusable worker process runs the detector implementations.

### Replacing an analysis

The site sends an opaque, random `analysisSessionId` and an ordered `analysisRequestRevision` with each upload. The browser keeps the identifier across reloads and tabs on the same origin. A newer accepted request cancels the session's pending or running analysis. Requests from another session, such as another visitor's browser, keep their own jobs. Uploads from existing clients can omit both fields.

The job endpoint reports `cancelled` for a superseded analysis. The browser stops polling the old job when it starts a replacement. The server signals cancellation to the worker and discards results that arrive after cancellation. A completed analysis leaves the worker process warm for the next job. Canceling a running analysis terminates that process and launches a fresh worker when the next job runs.

## Target boundaries

```text
Browser
  -> API
      -> durable job store / queue
          -> orchestration worker
              -> deterministic detector adapter
                  -> detector implementation
      <- result store
  <- job status / result
```

The development-agent workflow is separate from the product runtime:

```text
Human owner
  -> Orchestrator
      -> bounded specialists
      -> independent Evaluator
  -> approval / merge / release
```

## Principles

- Keep the public API independent from detector implementations.
- Use one normalized analysis-result contract across detectors.
- Persist job state before production scaling; process memory is acceptable only for local development.
- Make workflow state explicit and resumable.
- Measure detector quality and runtime against versioned evaluation samples.
- Require human approval for deployment, external writes, destructive actions, and material product tradeoffs.

## Incremental migration

1. Establish agent roles, task packets, contracts, and evaluation manifests.
2. Add contract and lifecycle tests around the existing server.
3. Extract detector dispatch behind a common adapter interface.
4. Extract job state and execution from the HTTP handler.
5. Introduce a durable queue/store only when deployment or workload requires it.
