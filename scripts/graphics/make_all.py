"""Rebuild the three Avyagraha graphics into docs/assets/ga/ (16:9, 4800 x 2700). Needs matplotlib, pandas and playwright (Chrome).
Numbers come only from results/*_keys.json and data/; render() warns if any content overflows the canvas."""
import runpy, pathlib
here = pathlib.Path(__file__).resolve().parent
for s in ["ga_session1.py", "ga_session2.py", "roadmap.py"]:
    runpy.run_path(str(here / s), run_name="__main__")
