# AECI v4 English = AECI v3 English + dispatcher dashboard layout

Copy of `D:\AECI_v3_English` (frozen in `D:\AECI_v3_FROZEN_2026-11-14`). Only the dashboard changed:

| File | Change |
|---|---|
| `conversational_agent\.streamlit\config.toml` | dark dispatcher theme |
| `conversational_agent\dashboard\app.py` | decision-first layout; the v3 panels moved into 5 tabs below the live view |
| `conversational_agent\dashboard\components.py` | new `v4_*` functions (header chips, call-decision banner, 4 tiles, live transcript, voice panel); v3 functions unchanged |
| `conversational_agent\tests\test_dashboard_v4.py` | renders the v4 layout from a real engine snapshot |

Engine, bridge, models, voice add-on and dialogue are byte-for-byte the same as v3. Run: `start_aeci.bat`.
To go back: use `D:\AECI_v3_English\start_aeci.bat`.
