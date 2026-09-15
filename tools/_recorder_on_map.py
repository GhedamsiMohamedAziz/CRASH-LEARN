"""Run sim_recorder.py on a chosen map (it has no --map flag). Used by part2_races.py.

    PART2_MAP=Spa python tools/_recorder_on_map.py --steps ... (same args as sim_recorder)
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulation"))
import env_simulation as S  # noqa: E402

S.set_map(os.environ["PART2_MAP"])
sys.argv = ["sim_recorder.py"] + sys.argv[1:]
runpy.run_path(os.path.join(os.path.dirname(S.__file__), "sim_recorder.py"), run_name="__main__")
