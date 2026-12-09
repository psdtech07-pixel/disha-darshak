# Contributing

## Before opening a pull request

1. Keep changes focused and preserve the tracker interface used by
   `simulation/simulation.py`.
2. Do not commit generated detection logs, local editor settings, credentials,
   or private demo footage.
3. Run the syntax check from the repository root:

   ```bash
   python -m py_compile gantry_app.py simulation/simulation.py
   ```

4. Describe the behavior changed and the checks you ran in the pull request.

For substantial changes, open an issue first to agree on the approach.
