"""Smoke test the Streamlit form without launching a browser."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
app.run()
for missing in (False, True):
    app.checkbox[0].set_value(missing)
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert len(app.metric) == 2
    rate, risk = [float(m.value.rstrip("%")) for m in app.metric]
    assert rate > 0 and 0 <= risk <= 100
    print("Missing score", missing, rate, risk)
