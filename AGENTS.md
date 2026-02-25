# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

A single-service Python/Streamlit financial dashboard. See `README.md` for the canonical run command.

### Running the app

```bash
streamlit run app.py --server.port 8501 --server.headless true --server.enableCORS false --server.enableXsrfProtection false
```

The app fetches live data from Yahoo Finance on every load (~10-20 s). Internet access is required; there is no offline/mock mode.

### Caveats

- `pip install` places binaries in `~/.local/bin`. Ensure `PATH` includes that directory (already configured in `~/.bashrc`).
- No test suite exists in this repository. Validate changes by running the app and exercising the UI manually.
- No linter or type-checker is configured. You may use `python3 -m py_compile <file>` for syntax checks.
- The `yfinance` library occasionally rate-limits or returns partial data. If the dashboard shows errors on load, wait a moment and click **Refresh Data** in the sidebar.
