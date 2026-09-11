import numpy as np
import pandas as pd
from pathlib import Path


def save_pn_as_files(
    pn,
    path
):
    places_info = pd.DataFrame()
    places_info["place_name"] = pn.place_names
    places_info["m_0"] = pn.m_0
    places_info["m_target"] = pn.m_target
    places_info["delay"] = pn.delay

    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True)
    np.savetxt(path / "C_pre.csv", pn.C_pre, delimiter=',', fmt="%d")
    np.savetxt(path / "C_post.csv", pn.C_post, delimiter=',', fmt="%d")
    places_info.to_csv(path / "places_info.csv")
