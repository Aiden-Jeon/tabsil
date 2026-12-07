"""`forecast_research/fev_run.py` with the arms of `wrapper_arms.py` registered (directions
section 5.3, read 3): `python fev_wrapper_arms.py --arm periods12 --model hf://aiden-jeon/tabsil@v1.2`
takes fev_run's arguments and environment (`FR_ARM`, `FR_MODEL`, `FR_TASKS`, ...). Both folders
must be on the path."""

import wrapper_arms

wrapper_arms.register()

import fev_run  # noqa: E402

if __name__ == "__main__":
    fev_run.main()
