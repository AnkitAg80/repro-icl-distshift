# Lessons

- When the human approves a named checkpoint as one work unit, apply the next approval gate after that checkpoint. Keep the component checks inside it and verify each before continuing.
- On the shared 16 GB laptop, serialize memory-heavy installs and runs. Batch evaluations in small blocks and confirm memory use after a reported allocation failure.
- Check how step time changes with batch size before extrapolating GPU hours. Use a measured target-card rate for the full-run decision and distinguish an assumed kernel convention from the paper's reported comparator.
- Check required caveats verbatim in the shared renderer and every generated page. When documenting precision, distinguish hardware support, library defaults, and settings recorded for the run.
