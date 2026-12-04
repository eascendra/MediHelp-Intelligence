"""Headless smoke test of every Streamlit page (streamlit.testing.AppTest). Exit code 1 if any page raises."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["Dashboard", "Nuevo paciente", "Predicción", "Evolución del paciente", "Gestión de camas", "Alertas", "Feedback",
         "Modelos", "Generador de datos"]


def main() -> int:
    os.chdir(ROOT)
    failures = 0
    for page in PAGES:
        t0 = time.time()
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
        at.run()
        at.radio(key="nav").set_value(page).run()
        if page == "Nuevo paciente":
            btn = [b for b in at.button if "Guardar" in b.label]
            if btn:
                btn[0].click().run()
        errs = list(at.exception)
        status = "OK" if not errs else "ERROR"
        failures += bool(errs)
        print(f"{status:5} {page:<25} {time.time() - t0:5.1f}s  elements={len(at.main)}")
        for e in errs:
            print("      ", e.message[:400])
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
