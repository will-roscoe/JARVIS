#! /usr/bin/env python3
"""Main script for running power calculations on Jupiter data."""
from jarvis.const import Presets
from jarvis.gen import get_datapaths, run_path_powercalc
from jarvis.utils import fpath
from jarvis.const import log
import objgraph
def get_params(**kwargs):
    defs = dict(
ignores={"groups": [], "visits": ["v05","v29"]},
byvisit=True,
segments=1,
coadd_dir=fpath("temp/coadds/"),
avg_dir=fpath("temp/rollavgs/"),
gifdir=fpath("temp/gifs/"),
outfile="auto",
extname="BOUNDARY",
remove="none",
window=5,
fig_config = {"auto":True},
config =  {"histogram":False, "figure":False, "dump_arrays":False, "update":False},

)
    if kwargs:
        for key, value in kwargs.items():
            if key in defs:
                if isinstance(defs[key], dict) and isinstance(value, dict):
                    defs[key].update(value)
                else:
                    defs[key] = value
            else:
                defs[key] = value
    return defs
def run_singles(always_ignore=["v05","v29",],run=["v01","v02","v04","v03","v15","v11","v12","v14","v16","v18","v19",
                                        "v20","v21","v23","v24","v08","v09","v10","v13"], params= {}):
    """Run pathfinder on single visits, working around memory issues."""
    for i in range(0, len(run)) if len(run) > 0 else []:
        ignores = always_ignore.copy() + run[:i] + run[i+1:]
        log.write(f"Running {i+1} of {len(run)} processing visit {run[i] if len(run) > 0 else 'all'}")
        params["ignores"] = {"groups": [], "visits": ignores}
        params["byvisit"] = True
        run_path_powercalc(**params)

if (__name__ == "__main__"):
    # run_path_powercalc(
    #     ignores={"groups": [], "visits": []},
    #     byvisit=True,
    #     segments=1,
    #     coadd_dir=fpath("temp/coadds"),
    #     avg_dir=fpath("temp/rollavgs"),
    #     gifdir=fpath("temp/gifs/1"),
    #     outfile="auto",
    #     extname="BOUNDARY",
    #     remove="none",
    #     window=5,
    #     config = {"generate_coadd":True,  "coadd_pathfinder":True,  "coadd_power":True,  "generate_avgs":False, "avg_power":False, "avg_pathfinder":False, "gif":True, "histogram":False, "figure":False, "dump_arrays":False, "update":False},
    #     fig_config = {"auto":True},
    # )

# default:



# Build coadded arrays, and run pathfinder manually

    # params1 = get_params(
    # config = {"generate_coadd":True,  "coadd_pathfinder":True,  "coadd_power":True,
    #                     "generate_avgs":False,  "avg_power":False,  "avg_pathfinder":False, "gif":False,
    #                     })
    # run_path_powercalc(**params1)

    log.write("Coadded arrays and pathfinder completed. Now generating averaged arrays.")
    # Build averaged arrays for a run using the coadded paths.
    params2 = get_params(
    config = {"generate_coadd":False,  "coadd_pathfinder":False,  "coadd_power":False,
            "generate_avgs":True,  "avg_power":True,"avg_coadd":True,"avg_pathfinder":False, "gif":True,},
    avg_dir=fpath("temp/rollavgs/coadd_avgs"),
    gifdir=fpath("temp/gifs/coadd_avgs"),
    )
    #run_singles(params=params2)
    log.write("Averaged arrays from coadded paths completed. Now generating averaged arrays from pathfinder paths.")

    # Build averaged arrays for a run using paths generated from the pathfinder.
    params3 = get_params(
    config = {"generate_coadd":False,  "coadd_pathfinder":False,  "coadd_power":False, 
            "generate_avgs":True,  "avg_power":True, "avg_coadd":False, "avg_pathfinder":True, "gif":True,
                        },
    avg_dir=fpath("temp/rollavgs/pathed_avgs"),
    gifdir=fpath("temp/gifs/pathed_avgs"))
    #run_singles(params=params3)
    log.write("Averaged arrays from pathfinder paths completed. Now generating averaged arrays using both coadded and pathfinder paths.")
    # Build averaged arrays using both coadded and pathfinder paths.
    params4 = get_params(
    config = {"generate_coadd":False,  "coadd_pathfinder":False,  "coadd_power":False, 
            "generate_avgs":True,  "avg_power":True,  "avg_pathfinder":True,"avg_coadd":True, "merge_fdict_method":True, "gif":True,
                        },
    arr_config = ["flux", "power", "coords", "area"],
    avg_dir=fpath("temp/rollavgs/both_avgs"),
    gifdir=fpath("temp/gifs/both_avgs"),
    )
    #run_singles(params=params4)

    gifparams = get_params(
    config = {"generate_coadd":False,  "coadd_pathfinder":False,  "coadd_power":True, 
            "generate_avgs":False,  "avg_power":True,  "avg_pathfinder":True,"avg_coadd":True, "merge_fdict_method":True, "gif":True,
                        },
    arr_config = ["flux", "power", "coords", "area"],
    avg_dir=fpath("temp/rollavgs/both_avgs"),
    gifdir=fpath("temp/gifs/both_avgs"),
    )
    #run_singles(params=gifparams,
    #            )
    gifparams = get_params(
    config = {"generate_coadd":False,  "coadd_pathfinder":False,  "coadd_power":True, 
            "generate_avgs":False,  "avg_power":False,  "avg_pathfinder":False,"avg_coadd":False, "merge_fdict_method":True, "gif":True,
                        },
    arr_config = ["flux", "power", "coords", "area"],
    avg_dir=fpath("temp/rollavgs/both_avgs"),
    gifdir=fpath("temp/gifs/both_avgs"),
    )
    run_path_powercalc(**gifparams,
                )
    # from jarvis.plotting import cumhist_plot
    # from jarvis.utils import prepdfs
    # hsts = get_datapaths()
    # hst_datasets = prepdfs(hsts)
    # cumhist_plot(
    #     fpath("temp/histograms/"),
    #     hst_datasets,
    #     by_visit=True,
    #     by_type=True
    #    ,
    # )

