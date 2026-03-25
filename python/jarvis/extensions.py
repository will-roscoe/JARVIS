#!/usr/bin/env python3
"""jarvis.extensions.

- This module contains functions and classes that extend the functionality of the jarvis package.
- The functions and classes in this module are designed to be used in conjunction with the core functionality of the jarvis package.

Functions:
- pathfinder: A GUI tool to select contours from a fits file, for use in defining auroral boundaries.

Classes:
- QuickPlot: Predefined plotting functions for quick visualization of data in power.py [internal]
"""

import os
import warnings
from contextlib import suppress
from datetime import datetime, timedelta
from typing import ClassVar, Iterable, Optional, Union

import cmasher as cmr
import cv2
import imageio
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from astropy.io.fits import HDUList, Header
from astropy.io.fits import open as fopen
from matplotlib import rc_context, use
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle as Rectangle
from matplotlib.path import Path as mPath
from matplotlib.text import Text
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
from tqdm import tqdm

from .const import PF, log, usage_info
from .cvis import contourhdu, imagexy
from .plotting import apply_plot_defaults, figsize, prep_polarfits
from .transforms import azimeq_to_polar, azimuthal_equidistant
from .utils import (
    assign_params,
    ensure_dir,
    filename_from_path,
    fitsheader,
    fpath,
    get_datetime,
    hdulinfo,
    merge_fdicts,
    rpath,
    split_path,
    visit_to_group,
)

try:  # this is to ensure that this file can be imported without needing PyQt6 or PyQt5, eg for QuickPlot
    from PyQt6 import QtGui  # type: ignore #
except ImportError:
    log.write("Handling PyQt6 import error, trying PyQt5")
    try:
        from PyQt5 import QtGui  # type: ignore #
    except ImportError:
        log.write("Warning: PyQt6 or PyQt5 not found, pathfinder app may not function correctly")
delchars = "".join(c for c in map(chr, range(1114111)) if not c.isalnum() and c not in [" ", "_", "-"])
delmap = str.maketrans("", "", delchars)
def __getflaglabels(flag: str):
    """Return the ordered list of labels for a given flag."""
    ident = list(PF._cvtrans[flag].keys())
    ident.remove("info")
    ident.remove("kbtemplate")
    if len(ident) == 1:
        return [ident[0]]
    if "trans" not in ident:
        ret = ["" for _ in range(len(ident))]
        for k, v in zip(ident, [PF._cvtrans[flag][i][0] for i in ident]):
            ret[v] = k
    else:
        ident.remove("trans")
        ret = ["" for _ in range(len(ident))]
        for k, v in zip(ident, [PF._cvtrans[flag][i][0] for i in ident]):
            ret[PF._cvtrans[flag]["trans"].index(v)] = k
    return ret

def __getflagindex(flag: str, label: str):
    """Return the correct index of a given label for a given flag."""
    ident = PF._cvtrans[flag]
    if ident.get("trans", None) is None:
        return ident[label][0]
    return ident["trans"].index(ident[label][0])


# --------------------------------- Keybindings --------------------------------#
def __evalkbt(flag, label=None):
    """Evaluate the keybinding tooltip template for a given flag dictionary."""
    temp = PF._cvtrans[flag].get("kbtemplate", None)
    if "$label" in temp:
        if label is None:
            label = flag
        temp = temp.replace("$label", label)
    if "$flag" in temp:
        temp = temp.replace("$flag", flag)
    if "$extension" in temp:
        temp = temp.replace("$extension", PF._cvtrans[flag][label][-1] if len(PF._cvtrans[flag][label]) > 3 else "")
    if "$tooltip" in temp:
        temp = temp.replace("$tooltip", PF._cvtrans[flag][label][2])
    if "$info" in temp:
        temp = temp.replace("$info", PF._cvtrans[flag]["info"])
    return temp
PF._keybindings = {}  # Structure: {'key':('flag',value,'tooltip')}
for k, v in PF._cvtrans.items():
    for label in __getflaglabels(k):
        PF._keybindings[v[label][1]] = (k, label, __evalkbt(k, label))
        # 'key':('flag',value,'kb_tooltip')



def __gettooltip(flag, value=None, label=None):
    """Return the tooltip for a flag (and/or label/value combination), along with the correct keybinding, if available."""
    if label is not None:
        tt = PF._cvtrans[flag][label][2]
    elif value is not None:
        tt = PF._cvtrans[flag][__getflaglabels(flag)[value]][2]
    else:
        tt = PF._cvtrans[flag]["info"]
    kb = [
        k
        for k, v in PF._keybindings.items()
        if v[0] == flag and (label is None or v[1] == label) and (value is None or v[1] == value)
    ]
    return f"{tt} ({kb[0]})" if kb else tt


# ----------------------------- Style Definitions ------------------------------#



def __get_bg(ax):
    """Return the background color for a given axes."""
    return PF._bgs.get(ax.get_label(), PF._bgs.get("sidebar", PF._bgs.get("main", "#fff")))

global FIRST_RUN
FIRST_RUN = True
# ----------------------------- Configuration Validation ------------------------#


if FIRST_RUN:
    PF.validatecfg()


# ------------------------- pathfinder (Function) -----------------------------#
# changelog
# - port over cvis functions and params, ksize,morphex,fcmethod,cvh,lrange,fcmode
# - matplotlib figure and axes setup
# add in interactive elements
# add in pathsaving and button funcs
# add in tooltips
# add in clicktype
# add in keybindings
# add in fits descriptor
# add in persistence between consecutive runs
# add in falsecolor, mask
# add in saving of config to fits file
# add ability to change headername
# add in notes
# unify the config flags and keybindings with tooltips
# add in the ability to change the fixed luminance range [current]
# add in autoselect contour [current]
# add in config loading
# FUTURE
# integrate the hierarchy into the gui
report = log.get_logger("pathfinder")

def pathfinder(
    fits_dir: HDUList,
    show_tooltips: bool = True,
    headername: str = "BOUNDARY",
    do_steps: bool = False,
    show: bool = True,
    old=False,
    autosave=True,
    **persists,
) -> Union[bool, Union[np.ndarray, dict]]:
    r"""### *JAR:VIS* Pathfinder.

    > ***Requires PyQt6 (or PyQt5)***

    A GUI tool to select contours from a fits file. The tool allows the user to select luminosity samples from the image, and then to select a contour that encloses all of the selected samples. The user can then save the contour to the fits file, or to a new file if a save location is provided. The user can also change the morphological operations applied to the mask before finding the contours, the method used to find the contours, the method used to approximate the contours, and whether to use the convex hull of the contours. The user can also change the kernel size for the morphological operations.

    Args:
        fits_dir (str): The fits file to open.
        show_tooltips (bool): Whether to show tooltips when hovering over buttons.
        do_steps (bool): whether to save snapshots of the image at each step.
        headername (str): initial extname.
        show (bool): whether to show the GUI.
        old (bool): whether to use the old version of the pathfinder, which uses a different method of selecting contours, limited to 16 bit accuracy.
        autosave(bool): whether to always save on exit if a path is found

        persists:
            Configuration options.
            the following options in `persists` are case insensitive
                - REGISTER_KEYS (bool): whether to register keybindings [internal].
                - cmap (int): the initial image colormap flag.
                - tooltips (bool): whether to show tooltips when hovering over buttons
                - mask (int): the initial mask display flag
                - ACTION (int): the initial click action flag
                - MORPH (list[int]): the initial flags for morphological operations to apply to the mask before finding the contours
                - CHAIN (int): the initial flag for the method used to approximate the contours
                - CVH (bool):  whether to use convex hulls of the contours
                - KSIZE (int): the initial kernel size for the morphological operations
                - RETR (int): the initial flag for the method used to find the contours
                - FIXEDRANGE (list[float]):  the initial fixed luminance range, which is the lower and upper limit of valid luminances
                - LUMXY (list[list[float,[float]]]): the initial luminosity samples. Each sample is a list of the form [lum, (x, y)]
                - IDXY (list[list[float]]): the initial ID pixel samples. This chooses the contour by finding first contour that contains the pixel samples, largest first.
                - AUTOID (list[float]): the initial autoselect contour sample. This chooses the contour by finding the nearest point to the autoselect point.
                - EXTNAME (str): the initial header name to save the contour to
                - path (np.ndarray): the initial path of the contour
                - snapshots (dict):  the initial snapshot arrays of the image at each step. [internal]
                - attrs (dict): attributes to save to the header of the contour array when saved. [internal]
                - conf (dict): contains configuration that can be loaded easier from a fits file previously saved.
                    - conf keys: `'LUMXY*'`:string of form ({lum},({x},{y})) [appends],`'IDXY*'`:string of form ({x},{y})[appends],`'AUTOID'|'AUTOCL'`: string of form ({x},{y}) [overwrites], `'MORPH'`: string of 01s[overwrites],`"ACTION"`[overwrites],`"CHAIN"`[overwrites], `"CVH"`[overwrites],`"KSIZE"`[overwrites], `"RETR"`[overwrites], `"FIXEDRANGE"`[overwrites].

    Note:
    the priority of methods is as follows:
    - luminosity: `FIXEDRANGE`(FR), `LUMXY`(XY)
    - lower bound: max(minimum XY, FR lower bound)
    - upper bound: min(maximum XY, FR upper bound)
    - contour identification: `IDXY`, `AUTOID`

    minimum parameters required to run in `show=False` mode (assuming defaults are used):
    - either FIXEDRANGE or >=2 LUMXY points
    - either AUTOID or >=1 IDXY points

    Returns:
        None or the selected contour path, if `show=False`.

    """
    use("QtAgg")
    report(f"Starting pathfinder with params: {",".join([str(fl) for fl in [fits_dir,show_tooltips,headername,do_steps,show,old,autosave,persists]])}")
    fontManager.addfont(fpath("python/jarvis/resources/FiraCodeNerdFont-Regular.ttf"))
    with rc_context(rc={"font.family": "FiraCode Nerd Font", "axes.unicode_minus": False,"toolbar": "None","font.size": 8,"keymap.fullscreen": "","keymap.home": "","keymap.back": "","keymap.forward": "","keymap.pan": "","keymap.zoom": "","keymap.save": "","keymap.quit": "","keymap.grid": "","keymap.yscale": "","keymap.xscale": "","keymap.copy": "",},):
        global ACTIVE_FITS,imlim,normlim  #:HDUList
        ACTIVE_FITS = fopen(fits_dir, "readonly")
        # generate a stripped down, grey scale image of the fits file, and make normalised imagempl.rcParams['toolbar'] = 'None'
        if old:
            report("Using old pathfinder method")
            proc = prep_polarfits(assign_params(ACTIVE_FITS, fixed="LON", full=True))
            img = imagexy(proc, cmap=cmr.neutral, ax_background="white", img_background="black")
            cliplims = [0,255]
            normed = img
        else:
            cliplims = [0, 1000]
            img_p = azimuthal_equidistant(ACTIVE_FITS, clip_low=cliplims[0], clip_high=cliplims[1],
                                           arr_bg=cliplims[0], proj_bg=cliplims[1])
            # multiply by some factor since we have to convert to int:
            img = img_p#*CONST.gustin_factor# * 1000 #* now in Rayleighs (from counts)
            # new image outputs with actual pixel values, and negatives clipped. we would want to normalize this still,
            # taking into consideration that the highest value is likely 6-10+ orders of magnitude higher than the target
            # make normed logaritmic, maximum at 1
            #img = contrast_adjust(img) # np.sqrt(log(img + 1)) #noqa: ERA001
            normed = img

        def normalize01(lum_val,cliplim=cliplims, invert=False):
            """Take a value in the range of the image, and return the value in the range of the normalised image (ie 0-1024), if normalize=True."""
            ret = lum_val / cliplim[1] if not invert else lum_val * cliplim[1]
            report(f"Normalizing {lum_val} to {ret} with {cliplim} as lims and {invert=}")
            return ret

        global view_config, cv_config, active_selections, result, FIRST_RUN
        result = {"EXTNAME": persists.get("EXTNAME", headername),"path": persists.get("path"),"snapshots": {},"attrs": {},}
        if do_steps:
            result["snapshots"]["img_0.png"] = img.copy()
        if FIRST_RUN:
            report("Running first run cfgs")
            if show:
                _get_pathfinderhead()  # tqdm.write('(Press # to print keybindings)')
            FIRST_RUN = False
            if show:
                view_config = PF.defaults.view_config
                view_config.update({"tooltips": show_tooltips})
            cv_config = PF.defaults.cv_config
            active_selections = {"LUMXY": [], "IDXY": [], "AUTOID": None}
        report("Initial Configs: "+f"{view_config=}" if show else ""+f"{cv_config=}"+f"{active_selections=}"+f"{result=}")

        for k, v in cv_config.items():
            if k.upper() ==  "FIXEDRANGE": #noqa: SIM102
                if "FIXEDRANGE" in persists:
                    if "RANGE" in persists["FIXEDRANGE"]:
                        cv_config["FIXEDRANGE"] =  persists["FIXEDRANGE"]
                    else:
                        cv_config["FIXEDRANGE"]["RANGE"] = persists["FIXEDRANGE"]
            cv_config[k] = persists.get(k, persists.get(k.lower(), persists.get(k.upper(), v)))
        if show:
            for k, v in view_config.items():
                view_config[k] = persists.get(k, persists.get(k.lower(), persists.get(k.upper(), v)))
        for k, v in active_selections.items():
            active_selections[k] = persists.get(k, persists.get(k.lower(), persists.get(k.upper(), v)))
        for k, v in result.items():
            result[k] = persists.get(k, persists.get(k.lower(), persists.get(k.upper(), v)))

        if len(cv_config["FIXEDRANGE"]["RANGE"])!=2:
            cv_config["FIXEDRANGE"]["RANGE"] = PF.defaults.cv_config["FIXEDRANGE"]["RANGE"]
        cv_config["FIXEDRANGE"]["DEF"] = cv_config["FIXEDRANGE"]["RANGE"]
        # set up global variables needed for the click event and configuration options
        result["attrs"] = {"LMIN": -np.inf,"LMAX": np.inf,"NUMPTS": np.nan,"XYA_CT": np.nan,"XYA_CTP": np.nan,"XYA_IMG": (np.pi * (normed.shape[0] / 2) ** 2) / 2,}
        report("Configs:"f"{view_config=}" if show else ""f"{cv_config=}"f"{active_selections=}"f"{result=}")

        def __approx_contour_area_pct(contourarea):
            num = contourarea / result["attrs"]["XYA_IMG"] * 100
            if num < 0.01:
                return f"{num:.2e}%"
            return f"{num:.2f}%"

        # set up the figure and axes
        if show:
            report("Setting up figure")
            fig = plt.figure(figsize=(12.8, 7.2))
            qapp = fig.canvas.manager.window
            qapp.setWindowTitle(f"JAR:VIS Pathfinder ({fits_dir})")
            iconpath = fpath("python/jarvis/resources/aa_asC_icon.ico")
            qapp.setWindowIcon(QtGui.QIcon(iconpath))
            # gs: 1 row, 2 columns, splitting the figure into plot and options
            gs = fig.add_gridspec(1, 2, wspace=0.02, hspace=0, width_ratios=[4, 1.5], left=0, right=1, top=1, bottom=0)
            # mgs: 17 rows, 12 columns, to layout the options
            mgs = gs[1].subgridspec(12, 12, wspace=0, hspace=0, height_ratios=[0.2, 0.2, 0.15, 0.2, 0.2, 0.5, 0.5, 0.15, 0.05, 1, 1.5, 1.5])
            mgs = gs[1].subgridspec(12, 12, wspace=0, hspace=0, height_ratios=[0.2, 0.2, 0.15, 0.2, 0.2, 0.5, 0.5, 0.15, 0.05, 1, 1.5, 1.5])
            # layout the axes in the gridspecs
            linfax = fig.add_subplot(mgs[0:2, :8], label="infotext")  # text box for information, top right
            clax = fig.add_subplot(mgs[0, 8:], label="CLOSE")  # close button
            sbax = fig.add_subplot(mgs[1, 8:], label="SAVE")  # save button
            headernameax = fig.add_subplot(mgs[2, 8:], label="headername")  # text box for header name
            rbax = fig.add_subplot(mgs[3, 8:], label="RESET")  # reset button
            fsax = fig.add_subplot(mgs[4, 8:], label="FSCRN")  # fullscreen button
            flax = fig.add_subplot(mgs[2:5, :8], label="ACTION", facecolor=PF._bgs["sidebar"])  # click mode selection
            retrax = fig.add_subplot(mgs[5, :8], label="RETR", facecolor=PF._bgs["sidebar"])  # contour retrieval mode selection
            morphax = fig.add_subplot(mgs[5:7, 8:], label="MORPH", facecolor=PF._bgs["sidebar"])  # morphological operations selection
            chainax = fig.add_subplot(mgs[6, :8], label="CHAIN", facecolor=PF._bgs["sidebar"])  # contour approximation method selection
            ksizeax = fig.add_subplot(mgs[8, :8], label="KSIZE", facecolor=PF._bgs["sidebar"])  # kernel size selection
            cvhax = fig.add_subplot(mgs[7:9, 8:], label="CHAIN", facecolor=PF._bgs["sidebar"])  # convex hull selection
            ksizesubax = fig.add_subplot(mgs[7, :8], label="KSIZE", facecolor=PF._bgs["sidebar"])  # kernel size display
            fitinfoax = fig.add_subplot(mgs[9, :], label="fitinfo", facecolor=PF._bgs["sidebar"])  # fit information display
            lax = fig.add_subplot(mgs[-1, :], label="legend", facecolor=PF._bgs["legend"])  # legend
            ax = fig.add_subplot(gs[0], label="main", zorder=11)  # main plot
            mmgs = mgs[10, :].subgridspec(2, 1, wspace=0, hspace=0, height_ratios=[10, 1])  # note textbox
            noteax = fig.add_subplot(mmgs[0], label="notes", zorder=-10, facecolor=PF._bgs["legend"])  # fig.add_axes(ax.bbox.bounds, label='note', facecolor='#fff5', zorder=10)

            global noteattrs
            noteattrs = {"active": False, "text": "", "cursor": 0}
            kmap = {"enter": "\n", "space": " ", "tab": "\t"}
            _modind = ("caps", "shift", "ctrl", "alt")
            notebox = noteax.text(0,0.5,noteattrs["text"],fontsize=8,color="black",ha="left",va="center",wrap=True,bbox={"lw": 0},zorder=200)
            noteax.set_axis_off()
            if show_tooltips:
                tooltipax = fig.add_subplot(mgs[10, :], label="tooltip", facecolor="#000")
                tooltip = tooltipax.text(0.012,0.98,"",fontsize=6,color="black",ha="left",va="top",wrap=True,bbox={"facecolor": "white", "alpha": 0.5, "lw": 0},zorder=10,
                )
            axs = [ax, lax, rbax,linfax,retrax,morphax,chainax,flax,sbax,cvhax,ksizeax,fitinfoax,clax,ksizesubax,fsax,noteax,] + ([tooltipax] if show_tooltips else [])
            axgroups = {"buttons": [rbax, sbax, clax, fsax],"textboxes": [linfax, fitinfoax],"options": [retrax, morphax, chainax, cvhax, ksizeax, ksizesubax, flax],"legends": [lax],}

            linfax.text(0.5,0.5,"Select at least 2 or more\nLuminosity Samples",fontsize=8,color="black",ha="center",va="center",)
            # final plot initialisation
            ksizeax.set_facecolor("#fff")
            for a in axs:
                a.xaxis.set_visible(False)
                a.yaxis.set_visible(False)
            fig.set_facecolor("black")
            ax.imshow(normed, cmap=PF.cmap_cycler[view_config["cmap"]], zorder=0)

        def __event_save(*_):
            global result, ACTIVE_FITS
            if result["path"] is not None:
                report("Saving contour to fits file at index"+str(len(ACTIVE_FITS)))
                ACTIVE_FITS.close(closed=True)
                #del ACTIVE_FITS
                ACTIVE_FITS = fopen(fits_dir, "update") #> WARNING: we need to be careful here now, because changes to data or header will autosave.
                report(f"{ACTIVE_FITS._file.mode=!s}, {repr(ACTIVE_FITS._file)=!s}")
                pth = result["path"].reshape(-1, 2)
                pth = azimeq_to_polar(pth, img=normed, rlim=40)
                if do_steps:
                    for k, v in result["snapshots"].items():
                        cv2.imwrite(fpath(f"figures/{k}"), v)
                nhattr = result["attrs"]
                nhattr |= {}
                nhattr |= __generate_conf_output()
                nhattr |= __generate_coord_output()
                nhattr |= {m: fitsheader(ACTIVE_FITS, m) for m in ["UDATE", "YEAR", "VISIT", "DOY", "EXPT"]}
                if show:#noqa: SIM102
                    if noteattrs["text"] not in ["", None]:#neccesary since noteattrs not defined when show==False
                        notes = noteattrs["text"].replace("\n", " " * 32)
                        notes = "".join([char if ord(char) < 128 else f"\\x{ord(char):02x}" for char in notes])
                        nhattr["NOTES"] = notes
                for k, v in nhattr.items():
                    if v in [np.nan, np.inf, -np.inf]:
                        raise KeyError(f"Key Mismatch: {v} is not a valid number, please check the value of {k}")
                header = Header(nhattr)
                extname = f'{result["EXTNAME"].upper()}'
                if extname in [hdu.name for hdu in ACTIVE_FITS]:
                    ver = max([hdu.ver for hdu in ACTIVE_FITS if hdu.name == extname]) + 1
                    ch = contourhdu(pth, name=extname, header=header, ver=ver)
                else:
                    ch = contourhdu(pth, name=extname, header=header)
                ACTIVE_FITS.append(ch)
                ACTIVE_FITS.flush()
                report(f"Save Successful, contour added to fits file at index {len(ACTIVE_FITS)-1}")
                if show:
                    linfax.clear()
                    linfax.text(
                        0.5,
                        0.5,
                        "Save Successful, contour added\n to fits file at index" + str(len(ACTIVE_FITS) - 1),
                        **PF._infotextkws,
                    )
                    fig.canvas.blit(linfax.bbox)
                    __redraw_displayed_attrs()
            else:
                report("Save Failed: No contour selected to save")

        stepmap = [i*10**j for (i,j) in [(1,-5),(5,-5),(1,-4),(5,-4),(1,-3),(5,-3),(1,-2),(5,-2),(1,-1),(5,-1),]]
        def __range_change_key(val):
            """Ranges are stored as float between 0-1."""
            val = __getflagindex("FIXLRANGE", val)
            fixedrange = cv_config["FIXEDRANGE"]["RANGE"]
            is_active = cv_config["FIXEDRANGE"]["ACTIVE"]
            step = cv_config["FIXEDRANGE"]["STEP"]
            if val == 4: # reset
                fixedrange =cv_config["FIXEDRANGE"]["DEF"]
            elif val < 4: #increase/decrease limit
                ind = int(val > 1)  # 0 for min, 1 for max val::{L+,L-,U+,U-,T,R)
                fixedrange[ind] = np.clip(fixedrange[ind]+step*(1 - 2 * (val % 2)) ,0,1)
            elif val == 5: # toggle active
                is_active = not is_active
            elif val == 6: # cycle step
                step = stepmap[
                    stepmap.index(step) + 1
                    if stepmap.index(step) < len(stepmap) - 1
                    else 0
                ]
            report(f"FixedRange changing {val=}, {fixedrange=}, {is_active=}, {step=}")
            cv_config["FIXEDRANGE"].update({"RANGE":fixedrange, "ACTIVE":is_active, "STEP":step})
        if show:
            def __draw_contours(axes, contours, clinekws, ctextkws, limit=True):
                for i, contour in contours:
                    global __MAXCDRAWS
                    if '__MAXCDRAWS' not in globals():
                        __MAXCDRAWS = 0
                    if i == 0:
                        __MAXCDRAWS = 0
                    if limit:
                        if __MAXCDRAWS > PF.MAXCONTOURDRAWS and len(contour) < 2 and len(contour) > PF.MAXPOINTSPERCONTOUR:
                            continue
                        __MAXCDRAWS += 1
                    axes.scatter(*contour.T, **clinekws)
                    # add the first point to the end to close the contour
                    contour = np.append(contour, [contour[0]], axis=0)
                    cpath = mPath(contour.reshape(-1, 2))
                    axes.plot(*cpath.vertices.T, color=clinekws["color"], lw=clinekws["s"])
                    axes.text(contour[0][0][0], contour[0][0][1], f"{i}", **ctextkws)
        # main update function
        def __redraw_main(_):
            global active_selections, cv_config, view_config, result
            if do_steps:
                result["snapshots"]["img_1.png"] = normed.copy()
            if show:
                # debug print(cl)
                for a in [ax, lax, linfax]:
                    a.clear()
                    a.set_facecolor(__get_bg(a))
                ax.imshow(normed, cmap=PF.cmap_cycler[view_config["cmap"]], zorder=0)
                if (len(active_selections["IDXY"]) > 0 ):  # pxsc = [idpixels[0] for idpixels in active_selections["IDXY"]], [idpixels[1] for idpixels in active_selections["IDXY"]]
                    ax.scatter(*zip(*active_selections["IDXY"]), **PF._idpxkws)
                if (len(active_selections["LUMXY"]) > 0 ):  # scpc = [c[1][0] for c in active_selections["LUMXY"]], [c[1][1] for c in active_selections["LUMXY"]]
                    ax.scatter(*zip(*[c[1] for c in active_selections["LUMXY"]]), **PF._clickedkws)
            if len(active_selections["LUMXY"]) > 1 or cv_config["FIXEDRANGE"]["ACTIVE"]:
                lrange = cv_config["FIXEDRANGE"]["RANGE"] if cv_config["FIXEDRANGE"]["ACTIVE"]  else [0,1]

                if len(active_selections["LUMXY"]) > 1:
                    lrange = [
                        max(min(c[0] for c in active_selections["LUMXY"]), lrange[0]),
                        min(max(c[0] for c in active_selections["LUMXY"]), lrange[1])]
                mask = cv2.inRange(img, *[normalize01(lr, invert=True) for lr in lrange])
                if do_steps:
                    result["snapshots"]["img_2.png"] = mask.copy()
                result["attrs"].update(
                    {"LMIN": lrange[0],"LMAX": lrange[1],"LMETHOD":"FIXEDL" if cv_config["FIXEDRANGE"]["ACTIVE"] else "IDPX"})
                # smooth out the mask to remove noise
                kernel = np.ones([cv_config["KSIZE"]] * 2)  # Small kernel to smooth edges
                for i, morph in enumerate(cv_config["MORPH"]):
                    mask = cv2.morphologyEx(mask, morph, kernel)
                    if do_steps:
                        result["snapshots"][f"img_2_{i}.png"] = mask.copy()
                if show: #noqa: SIM102
                    if view_config["mask"] != 0: # neccessary since view_config not defined when show==False
                        ax.imshow(mask, cmap=cmr.neutral if (view_config["mask"] in [1, 2]) else (cmr.neutral_r if view_config["mask"] in [3, 4] else cmr.guppy), alpha=(0.5 if view_config["mask"] in [1, 3, 5] else 1), zorder=0.1)
                # find the contours of the mask
                contours, hierarchy = cv2.findContours(image=mask, mode=cv_config["RETR"], method=cv_config["CHAIN"])
                if cv_config["CVH"]:  # Convex hull of the contours which reduces the complexity of the contours
                    contours = [cv2.convexHull(cnt) for cnt in contours]
                sortedcs = sorted(contours, key=lambda x: cv2.contourArea(x))
                sortedcs.reverse()
                if show:
                    txt = ""
                    if cv_config["FIXEDRANGE"]["ACTIVE"]:
                        txt += ("FIXED" + f"({cv_config["FIXEDRANGE"]["STEP"]:e})")
                    linfax.text(0.5,0.75,f"LRG=({lrange[0]:g},{lrange[1]:g})" + txt,**PF._infotextkws)
                # ------- Contour Selection -------#
                if len(active_selections["IDXY"]) > 0 or isinstance(
                    active_selections["AUTOID"], (list, tuple),
                ):  # if an id_pixel is selected, find the contour that encloses it
                    selected_contours = []
                    other_contours = []
                    if len(active_selections["IDXY"]) > 0:  # ------------ IDPX METHOD ------------#
                        for i, contour in enumerate(sortedcs):
                            if all(
                                cv2.pointPolygonTest(contour, id_pixel, False) > 0
                                for id_pixel in active_selections["IDXY"]
                            ):  # >0 means inside
                                selected_contours.append([i, contour])
                            else:
                                other_contours.append([i, contour])
                        # if a contour is found, convert the contour points to polar coordinates and return them
                    else:  # ------------ CLICK0 METHOD ------------#
                        co = [
                            (i, abs(cv2.pointPolygonTest(contour, active_selections["AUTOID"], True)))
                            for i, contour in enumerate(sortedcs)
                        ] + [(None, np.inf)]
                        chosen = min(co, key=lambda x: x[1])
                        if chosen[0] is not None:
                            selected_contours.append([chosen[0], sortedcs[chosen[0]]])
                        other_contours = [[i, contour] for i, contour in enumerate(sortedcs) if i != chosen[0]]
                    if len(selected_contours) > 0:
                            result["path"] = selected_contours[0][1]
                            result["attrs"].update(
                                {
                                    "NUMPTS": len(result["path"]),
                                    "XYA_CT": cv2.contourArea(result["path"]),
                                    "XYA_CTP": __approx_contour_area_pct(cv2.contourArea(result["path"])),
                                },
                            )
                    else:
                            result["path"] = None
                    # ------- Contour Drawing (with selections) -------#
                    if show:
                        __draw_contours(ax, selected_contours, PF._selectclinekws, PF._selectctextkws)
                        __draw_contours(ax, other_contours, PF._otherclinekws, PF._otherctextkws)
                        linfax.text(
                            0.5,
                            0.5,
                            f"Contours: {len(selected_contours)}({len(other_contours)} invalid)",
                            **PF._infotextkws,
                        )
                        if len (selected_contours) > 0:
                            linfax.text(
                                0.5,
                                0.25,
                                f'Area: {result["attrs"]["XYA_CTP"]}, N:{result["attrs"]['NUMPTS']}',
                                **PF._infotextkws | {"fontsize":10} )
                        selectedhandles = [
                            Line2D(
                                [0],
                                [0],
                                label=f"{i}, {__approx_contour_area_pct(cv2.contourArea(sortedcs[i]))}",
                                **PF._handles["selectedc"],
                            )
                            for i in [c[0] for c in selected_contours]
                        ]
                        otherhandles = [
                            Line2D(
                                [0],
                                [0],
                                label=f"{i}, {__approx_contour_area_pct(cv2.contourArea(sortedcs[i]))}",
                                **PF._handles["otherc"],
                            )
                            for i in [c[0] for c in other_contours]
                        ]
                        lax.legend(
                            handles=[*selectedhandles, *otherhandles][: min(PF.MAXLEGENDITEMS, len(otherhandles) - 1)],
                            **PF._legendkws,
                        )
                else:  # ------- Contour Drawing (without selections) -------#
                    if show:
                        __draw_contours(ax, list(enumerate(sortedcs)), PF._otherclinekws, PF._otherctextkws)
                        linfax.text(
                            0.5, 0.5, f"Contours: {len(sortedcs)}", **PF._infotextkws,
                        )
                        handles = [
                            Line2D(
                                [0],
                                [0],
                                label=f"{i}, {__approx_contour_area_pct(cv2.contourArea(sortedcs[i]))}",
                                **PF._handles["defc"],
                            )
                            for i in range(len(sortedcs))
                        ][: min(PF.MAXLEGENDITEMS, len(sortedcs) - 1)]
                        lax.legend(handles=handles, **PF._legendkws)
                        lax.set_facecolor(__get_bg(lax))
            else:  # ------- No Contours -------#
                if show:
                    linfax.text(
                        0.5,
                        0.5,
                        "Select at least 2 or more\nLuminosity Samples",
                        **PF._infotextkws,
                    )
                    lax.set_facecolor(__get_bg(ax))
            if show:
                if do_steps:
                    fig.savefig(fpath("figures/img_3.png"))
                fig.canvas.draw()
                fig.canvas.flush_events()
            return result["path"]
        def __on_click_event(event):
                global active_selections, cv_config, REGISTER_KEYS
                REGISTER_KEYS = event.inaxes != headernameax
                if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
                    click_coords = (int(event.xdata), int(event.ydata))
                    # get the luminance value of the clicked pixel
                    if cv_config["ACTION"] == 1:  # add luminosity
                        active_selections["LUMXY"].append([normalize01(img[int(event.ydata), int(event.xdata)]), click_coords])
                    elif cv_config["ACTION"] == -1:  # remove luminosity
                        if len(active_selections["LUMXY"]) > 0:
                            active_selections["LUMXY"].pop(
                                np.argmin(
                                    [
                                        np.linalg.norm(np.array(c[1]) - np.array(click_coords))
                                        for c in active_selections["LUMXY"]
                                    ],
                                ),
                            )
                    elif cv_config["ACTION"] == 2:  # add id pixel
                        active_selections["IDXY"].append(click_coords)
                    elif cv_config["ACTION"] == -2:  # remove id pixel
                        if len(active_selections["IDXY"]) > 0:
                            active_selections["IDXY"].pop(
                                np.argmin(
                                    [
                                        np.linalg.norm(np.array(c) - np.array(click_coords))
                                        for c in active_selections["IDXY"]
                                    ],
                                ),
                            )
                    elif (
                        cv_config["ACTION"] == 0 and event.button == 3
                    ):  # if not in any mode, right click to auto select the closest contour
                        active_selections["AUTOID"] = click_coords
                report(f"Click Event: {event.button=}, {event.xdata=}, {event.ydata=}, {active_selections=}")
                __redraw_main(None)
        if show:
            def __redraw_displayed_attrs():
                    global ACTIVE_FITS
                    visit, tel, inst, filt, pln, hem, cml, doy = fitsheader(ACTIVE_FITS, "VISIT", "TELESCOP", "INSTRUME", "FILTER", "PLANET", "HEMISPH", "CML", "DOY",)
                    dt = get_datetime(ACTIVE_FITS)
                    fitinfoax.text(0.04, 0.96, "FITS File Information", fontsize=10, color="black", ha="left", va="top")
                    pth = str(fits_dir)
                    pthparts = []
                    if len(pth) > 30:
                        parts = split_path(rpath(pth))
                        while len(parts) > 0:
                            stick = parts.pop(-1)
                            if len(parts) > 0:
                                if len(stick) + len(parts[-1]) < 30:
                                    parts[-1] += stick
                                else:
                                    pthparts.append(stick)
                            else:
                                pthparts.append(stick)
                    else:
                        pthparts.append(pth)
                    pthparts.reverse()
                    hdulinf = hdulinfo(ACTIVE_FITS, include_ver=True)

                    def hdupart(hdul):
                        template = "{i} {name} ({type})"
                        lent = len(hdul)
                        hduc = [template.format(i=i, name=h["name"], type=h["type"]) for i, h in enumerate(hdul)]
                        rows = 4 if lent >= 7 else 3 if lent >= 3 else lent
                        maxwidth = max([len(h) for h in hduc])
                        hduc = [h.ljust(maxwidth) for h in hduc]
                        addempties = rows - (lent % rows)
                        if addempties < rows:
                            hduc += [" ".ljust(maxwidth) for _ in range(addempties)]
                        # split into 4 parts
                        hduc = [hduc[i::rows] for i in range(rows)]
                        hduc = [" ".join(hduc[i]) for i in range(rows)]
                        return [["HDUs", hduc[0]]] + [[" ", hduc[i]] for i in range(1, rows)]

                    hdup = hdupart(hdulinf)
                    ctxt = [["File", f"{pthparts[0]}"],*[[" ", f"{p}"] for p in pthparts[1:]],["Inst.", f"{inst} ({tel}, {filt} filter)"],["Obs.", f"visit {visit} of {pln} ({hem})"],
                    ["Date", f'{dt.strftime("%d/%m/%Y")}, day {doy}'],["Time", f'{dt.strftime("%H:%M:%S")}(ICRS)'],["CML", f"{cml:.4f}°"], *hdup,]
                    # ['HDUs',f"{0} {hdulinf[0]['name']}({hdulinf[0]['type']})"], *[[" ", f"{i} {h['name']}({h['type']})"] for i,h in enumerate(hdulinf[1:],1)]]
                    tl = fitinfoax.table(cellText=ctxt,cellColours=[[PF._bgs["sidebar"], PF._bgs["sidebar"]] for i in range(len(ctxt))],**PF._tablekws)
                    tl.visible_edges = ""
                    tl.auto_set_font_size(False)
                    tl.set_fontsize(8)
                    for key, cell in tl.get_celld().items():
                        cell.set_linewidth(0)
                        cell.PAD = 0
                        if key[0] < len(pthparts) and key[1] == 1:
                            cell.set_fontsize(max(8 - len(pthparts) + 1, 5))
                        if key[0] >= len(pthparts) + 5 and key[1] == 1:
                            cell.set_fontsize(max(8 - len(hdulinf) + 1, 5))
                    fig.canvas.blit(fitinfoax.bbox)

            __redraw_displayed_attrs()

        def __generate_conf_output():
            """Return the current configuration options in a dictionary, encoding the values as integers or binary strings to save to the fits file."""
            global cv_config
            m_ = [0] * 8
            for m in cv_config["MORPH"]:
                m_[m] = 1
            m_ = "".join([str(i) for i in m_])
            returnparts = {x: cv_config.get(x) for x in ["RETR", "CHAIN", "CVH", "KSIZE"]}
            returnparts |= {"MORPH": m_, "CONTTIME": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            report("cv_config requested export:", returnparts)
            return returnparts

        def __load_conf_output(conf):
            """Load the configuration options from a dictionary, decoding the values from integers or binary strings."""
            report(f"cv_config requested import: {conf}")
            global cv_config
            lrange_ = [0, 1]
            for k, v in conf.items():
                if k == "MORPH":
                    cv_config["MORPH"] = [i for i in range(8) if v[i] == "1"]
                    report(f"{cv_config['MORPH']=} from {v=}")
                elif k in cv_config:
                    cv_config[k] = v
                    report(f"{k=} {v=}")
                if k == "LMIN":
                    lrange_[0] = v

                elif k == "LMAX":
                    lrange_[1] = v
            if lrange_ != [0, 1]:
                report(f"{lrange_=}")
                cv_config["FIXEDRANGE"]["RANGE"] = lrange_
                cv_config["FIXEDRANGE"]["ACTIVE"] = True

        def __generate_coord_output():
            """Return the current selected coordinates to save to the fits file."""
            global active_selections
            ret = {}
            for i, coord in enumerate(active_selections["LUMXY"]):
                ret[f"LUMXY_{i}"] = f"{coord[0]:.3f},({coord[1][0]},{coord[1][1]})"
            for i, coord in enumerate(active_selections["IDXY"]):
                ret[f"IDXY_{i}"] = f"({coord[0]},{coord[1]})"
            if active_selections["AUTOID"] is not None and len(active_selections["AUTOID"]) == 2:
                ret["AUTOID"] = f"({active_selections['AUTOID'][0]},{active_selections['AUTOID'][1]})"
            report(f"active_selections requested export: {ret}")
            return ret

        def __load_coord_output(conf):
            """Load the selected coordinates from a dictionary."""
            global active_selections
            report(f"active_selections requested import: {conf}")
            for k in active_selections:
                active_selections[k] = []
            for k, v in conf.items():
                if k.startswith("LUMXY"):
                    spl =v.split(",")
                    lum = float(spl[0])
                    xy = [int(spl[1][1:]), int(spl[2][:-1])]
                    report(f"LUMXY={v} ---> {[lum, xy]}")
                    active_selections["LUMXY"].append([lum, xy])
                elif k.startswith("IDXY"):
                    xy = v.replace("(", "").replace(")", "").split(",")
                    active_selections["IDXY"].append([int(xy[0]), int(xy[1])])
                    report(f"IDXY={v} ---> {[int(xy[0]), int(xy[1])]}")
                elif k == "AUTOID" or k == "AUTOCL":
                    xy = v.replace("(", "").replace(")", "").split(",")
                    active_selections["AUTOID"] = [int(xy[0]), int(xy[1])]
                    report(f"AUTOID={v} ---> {[int(xy[0]), int(xy[1])]}")
        def __load_conf(conf):
            """Load the configuration and selected coordinates from a dictionary."""
            __load_conf_output(conf)
            __load_coord_output(conf)
            if show:
                __redraw_main(None)

        if "conf" in persists:
            __load_conf(persists["conf"])
        # config gui elements
        # ---- SAVE button ----#
        if show:
            bsave = Button(sbax, "Save       " + "\ueb4b")
            bsave.on_clicked(__event_save)
            # ---- RESET button ----#
            breset = Button(rbax, "Reset      " + "\uf0e2")

            def __event_reset(*_):
                global active_selections, view_config, cv_config
                for key in active_selections:
                    active_selections[key] = []
                for key in cv_config:
                    if key in ["MORPH", "RETR", "CHAIN", "CVH", "KSIZE"]:
                        cv_config[key] = persists.get(key, cv_config[key])
                for key in view_config:
                    if key in ["mask", "cmap"]:
                        view_config[key] = persists.get(key, view_config[key])
                __range_change_key(4)
                __redraw_main(None)

            breset.on_clicked(__event_reset)
            # ---- RETR options ----#
            retrbts = RadioButtons(retrax, __getflaglabels("RETR"), active=0)

            def __event_retr(label):
                """Set the global variable G_fcmode to the correct value based on the label."""
                global cv_config
                cv_config["RETR"] = PF._cvtrans["RETR"][label][0]

            retrbts.on_clicked(__event_retr)
            # ---- MORPH options ----#
            bopts = __getflaglabels("MORPH")
            acts = [PF._cvtrans["MORPH"][b][0] in cv_config["MORPH"] for b in bopts]
            morphbts = CheckButtons(morphax, bopts, acts)

            def __event_morphex(lb):
                """Toggle the morphological operations in G_morphex based on the label, add if not present, remove if present."""
                global cv_config
                if PF._cvtrans["MORPH"][lb][0] in cv_config["MORPH"]:
                    cv_config["MORPH"].remove(PF._cvtrans["MORPH"][lb][0])
                else:
                    cv_config["MORPH"].append(PF._cvtrans["MORPH"][lb][0])

            morphbts.on_clicked(__event_morphex)
            # ---- CHAIN options ----#
            chainbts = RadioButtons(
                chainax, __getflaglabels("CHAIN"), active=PF._cvtrans["CHAIN"]["trans"][cv_config["CHAIN"]],
            )

            def __event_chain(label):
                """Set the global variable G_fcmethod to the correct value based on the label."""
                global cv_config
                cv_config["CHAIN"] = PF._cvtrans["CHAIN"][label][0]

            chainbts.on_clicked(__event_chain)
            # ---- CLOSE button ----#
            bclose = Button(clax, "Close      " + "\ue20d", color="#ffaaaa", hovercolor="#ff6666")
            def __event_close(*_):
                """Close the figure."""
                if autosave and result["path"] is not None:
                    __event_save()
                plt.close()

            bclose.on_clicked(__event_close)
            # ---- CVH options ----#
            cvhbts = CheckButtons(cvhax, ["Convex Hull"], [cv_config["CVH"]])

            def __event_cvh(*_):
                """Toggle the G_cvh variable."""
                global cv_config
                cv_config["CVH"] = not cv_config["CVH"]

            cvhbts.on_clicked(__event_cvh)
            # ---- KSIZE options ----#
            ksizeslider = Slider(
                ksizeax,
                "",
                valmin=1,
                valmax=11,
                valinit=cv_config["KSIZE"],
                valstep=2,
                color="orange",
                initcolor="None",
            )
            ksizeax.add_patch(
                Rectangle(
                    (0, 0), 1, 1, facecolor="#fff", lw=1, zorder=-1, transform=ksizeax.transAxes, edgecolor="black",
                ),
            )
            ksizeax.add_patch(
                Rectangle((0, 0.995), 5 / 12, 1.005, facecolor="#fff", lw=0, zorder=10, transform=ksizeax.transAxes),
            )

            def __event_ksize(val):
                """Set the global variable G_ksize to the slider value, and update the displayed value."""
                global cv_config
                ksizeax.set_facecolor("#fff")
                cv_config["KSIZE"] = int(val)
                ksizesubax.clear()
                ksizesubax.text(
                    0.1, 0.45, f'ksize: {cv_config["KSIZE"]}', fontsize=8, color="black", ha="left", va="center",
                )
                fig.canvas.blit(ksizesubax.bbox)
                __redraw_main(None)
            ksizeslider.on_changed(__event_ksize)
            # ---- SELECTMODE options ----#
            selradio = RadioButtons(
                flax,
                ["None", "Add Luminosity", "Remove Luminosity", "Add IDPX", "Remove IDPX"],
                active=0,
                radio_props=PF._radioprops,
                label_props=PF._labelprops,
            )
            def __event_select(label):
                """Set the global variable G_clicktype to the correct value based on the label."""
                global cv_config
                ret = 0
                if "Luminosity" in label:
                    ret = 1
                elif "IDPX" in label:
                    ret = 2
                if "Remove" in label:
                    ret = -ret
                cv_config["ACTION"] = ret

            selradio.on_clicked(__event_select)
            # ---- FULLSCREEN button ----#
            bfullscreen = Button(fsax, "Fullscreen " + "\uf50c")
            def __event_fullscreen(*_):
                fig.canvas.manager.full_screen_toggle()

            bfullscreen.on_clicked(__event_fullscreen)
            if "conf" in persists:
                __load_conf(persists["conf"])

            # ---- CLICK options ----#
            click_event = fig.canvas.mpl_connect("button_press_event", __on_click_event)  # noqa: F841

            # ---- HOVER options ----#
            def __on_mouse_move_event(event):
                inax = event.inaxes
                global view_config
                if view_config["tooltips"] and inax in axgroups["options"] + axgroups["buttons"]:
                    axlabel = inax.get_label()
                    txts = [t for t in [t for t in inax.get_children() if isinstance(t, Text)] if t.get_text() != ""]
                    # now find if the mouse is over any of the texts
                    txt = None
                    for t in txts:
                        if t.contains(event)[0]:
                            txt = t
                            break
                    if txt is not None:
                        item = txt.get_text()
                        try:
                            lbl, inf = [
                                f"{axlabel}.{item}",
                                f"{PF._cvtrans[axlabel][item][2]} [key: { PF._cvtrans[axlabel][item][1]}]",
                            ]
                        except KeyError:
                            trans = PF._cvtrans[axlabel]
                            lbl, inf = [axlabel, trans["info"]]
                            if len(trans) == 3:
                                inf += f"[key: {trans[axlabel][1]}]"
                    else:
                        trans = PF._cvtrans[axlabel]
                        lbl, inf = [axlabel, trans["info"]]
                        if len(trans) == 3:
                            inf += f"[key: {trans[axlabel][1]}]"

                    tooltip.set_text(f"{lbl}: {inf}")
                    fig.canvas.draw_idle()
                    fig.canvas.blit(tooltipax.bbox)
                if inax == ax:
                    fig.canvas.set_cursor(3)
                elif inax in axgroups["options"] + axgroups["buttons"]:
                    fig.canvas.set_cursor(2)
                else:
                    fig.canvas.set_cursor(1)

            hover_event = fig.canvas.mpl_connect("motion_notify_event", __on_mouse_move_event)  # noqa: F841
            # ----TEXTENTRY----#
            textbox = TextBox(headernameax, "Header Name:", initial=result["EXTNAME"])


            def __on_headername_text_change(text: str):
                global result
                text = text.translate(delmap)
                result["EXTNAME"] = text.replace(" ", "_").replace()

            textbox.on_submit(__on_headername_text_change)

            # ----KEYEVENTS----#
            def __on_key_press_event(event):
                global view_config, noteattrs
                if noteattrs["active"]:
                    if event.key == next(k for k, v in PF._keybindings.items() if v[0] == "NOTES"):
                        noteattrs["active"] = False  # process the keybinding while in notes mode to exit notes mode
                        noteax.set(zorder=-10)
                        notebox.set(zorder=-10)
                        fig.canvas.blit(noteax.bbox)
                        notebox.set(bbox={"facecolor": "#fff0", "edgecolor": "#fff0"}, color="#fff0")
                        noteax.set(facecolor="#fff0")
                        view_config["REGISTER_KEYS"] = True
                    elif event.key in _modind:  # process modifiers
                        pass
                    else:  # process the keypress if not modifier or exit key
                        if notebox.zorder < ax.zorder:
                            notebox.set_zorder(ax.zorder + 2)
                        if noteax.zorder < ax.zorder:
                            noteax.set_zorder(
                                ax.zorder + 1,
                            )  # (this is a hack to make sure the text is on top of the axes when it is important)
                        elif event.key == "backspace":
                            if noteattrs["cursor"] != len(noteattrs["text"]):
                                noteattrs["text"] = (
                                    noteattrs["text"][: len(noteattrs["text"]) - noteattrs["cursor"] - 1]
                                    + noteattrs["text"][len(noteattrs["text"]) - noteattrs["cursor"] :]
                                )
                            noteattrs["cursor"] = min(noteattrs["cursor"], len(noteattrs["text"]))
                        elif event.key in ["left", "right"]:
                            if event.key == "left":
                                noteattrs["cursor"] = min(noteattrs["cursor"] + 1, len(noteattrs["text"]))
                            elif event.key == "right":
                                noteattrs["cursor"] = max(noteattrs["cursor"] - 1, 0)
                        elif len(event.key) == 1 or event.key in kmap:
                            k = kmap.get(event.key, event.key)
                            noteattrs["text"] = (
                                noteattrs["text"][: len(noteattrs["text"]) - noteattrs["cursor"]]
                                + k
                                + noteattrs["text"][len(noteattrs["text"]) - noteattrs["cursor"] :]
                            )
                            noteattrs["cursor"] = min(noteattrs["cursor"], len(noteattrs["text"]))
                        text = (
                            noteattrs["text"][: len(noteattrs["text"]) - noteattrs["cursor"]]
                            + "|"
                            + noteattrs["text"][len(noteattrs["text"]) - noteattrs["cursor"] :]
                        )
                        notebox.set_text("Notes:\n" + text)
                        fig.canvas.blit(noteax.bbox)
                        fig.canvas.draw()

                elif view_config["REGISTER_KEYS"]:
                    if event.key in PF._keybindings:
                        action, val, _ = PF._keybindings[event.key]
                        if action == "ACTION":
                            selradio.set_active(__getflagindex("ACTION", val))
                        elif action == "RETR":
                            retrbts.set_active(__getflagindex("RETR", val))
                        elif action == "MORPH":
                            morphbts.set_active(__getflagindex("MORPH", val))
                        elif action == "CHAIN":
                            chainbts.set_active(__getflagindex("CHAIN", val))
                        elif action == "CVH":
                            cvhbts.set_active(0)
                        elif action == "KSIZE":
                            ksizeslider.set_val(min(max(cv_config["KSIZE"] + (2 if val == "Increase" else -2), 1), 11))
                        elif action == "SAVE":
                            __event_save(None)
                        elif action == "SAVECLOSE":
                            __event_save(None)
                            __event_close(None)
                        elif action == "RESET":
                            __event_reset(None)
                        elif action == "FSCRN":
                            __event_fullscreen(None)
                        elif action == "CLOSE":
                            __event_close(None)
                        elif action == "TOOLTIP":
                            if val == "TOOLTIP":
                                view_config["tooltips"] = not view_config["tooltips"]
                            elif val == "ONSCREEN":
                                __show_key_menu(True)
                                return
                            else:
                                return
                        elif action == "KILL":
                            report("PATHFINDER: closing process.")
                            plt.close()
                            exit()
                        elif action == "MASK":
                            view_config["mask"] += 1
                            if view_config["mask"] >= 7:
                                view_config["mask"] = 0
                        elif action == "CMAP":
                            view_config["cmap"] += 1
                            if view_config["cmap"] >= len(PF.cmap_cycler):
                                view_config["cmap"] = 0

                        elif action == "NOTES":
                            noteattrs["active"] = True
                            view_config["REGISTER_KEYS"] = True
                            if notebox.zorder < ax.zorder:
                                notebox.set_zorder(ax.zorder + 2)
                            if noteax.zorder < ax.zorder:
                                noteax.set_zorder(ax.zorder + 1)
                            notebox.set_text("Notes:\n" + noteattrs["text"] + "_")
                            noteax.set_facecolor("#fff0")
                            notebox.set(bbox={"facecolor": "#fff0", "edgecolor": "#fff"}, color="#fff")
                            fig.canvas.blit(noteax.bbox)
                            fig.canvas.draw()
                        elif action == "FIXLRANGE":
                            __range_change_key(val)
                    if event.key in PF.HELPKEYS:
                        __output_keys_toterminal()
                    __redraw_main(None)

            global menulock
            menulock = False

            def __show_key_menu(_):
                global keybind, tab, menulock
                menulock = not menulock
                if menulock:
                    bboxord = [-0.1, 0, 1.1, 1]
                    keybind = ax.add_patch(
                        Rectangle(
                            bboxord[0:2],
                            bboxord[2],
                            bboxord[3],
                            facecolor="#fffa",
                            lw=1,
                            zorder=10,
                            edgecolor="black",
                            transform=ax.transAxes,
                            clip_on=False,
                        ),
                    )
                    keys, values = zip(*PF._keybindings.items())
                    coltexts = [
                        keys[: len(keys) // 2],
                        [v[2] for v in values[: len(keys) // 2]],
                        keys[len(keys) // 2 :],
                        [v[2] for v in values[len(keys) // 2 :]],
                    ]
                    coltexts = [list(c) for c in coltexts]
                    coltexts[0] = [f"{k} " "\u21e8" for k in coltexts[0]]
                    coltexts[2] = [f"{k} " "\u21e8" for k in coltexts[2]]
                    keylen = max([len(k) for k in keys])
                    v2len = max([len(v[2]) for v in values])
                    coltexts = [
                        [f"{k:>{keylen}}" for k in coltexts[0]],
                        [f" {v:<{v2len}}" for v in coltexts[1]],
                        [f"{k:<{keylen}}" for k in coltexts[2]],
                        [f" {v:<{v2len}}" for v in coltexts[3]],
                    ]
                    while len(coltexts[0]) != len(coltexts[2]):
                        if len(coltexts[0]) > len(coltexts[2]):
                            coltexts[2].append("")
                            coltexts[3].append("")
                        elif len(coltexts[0]) < len(coltexts[2]):
                            coltexts[0].append("")
                            coltexts[1].append("")
                        else:
                            break
                    v = [*zip(*coltexts)]
                    tab = ax.table(
                        cellText=v[1:],
                        cellLoc="left",
                        colLoc="left",
                        cellColours=[["#fff5"] * len(coltexts)] * len(coltexts[0][1:]),
                        colWidths=[0.1, 0.4] * (len(coltexts) // 2),
                        colColours=["#fff5"] * len(coltexts),
                        zorder=11,
                        bbox=bboxord,
                        edges="",
                        colLabels=v[0],
                        transform=ax.transAxes,
                    )
                    tab.AXESPAD = 0
                    tab.auto_set_column_width([0, 1])
                    tab.auto_set_column_width([2, 3])
                    tab.auto_set_font_size(True)

                    for (i, j), cell in tab.get_celld().items():
                        if i in [0, 2]:
                            cell.set_text_props(weight="800")
                        cell.PAD = 0
                        cell.set_fontsize(cell.get_fontsize() * 1.2)
                    tab.auto_set_font_size(False)

                    fig.canvas.blit(ax.bbox)
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                else:
                    __redraw_main(None)

            key_event = fig.canvas.mpl_connect("key_press_event", __on_key_press_event)  # noqa: F841
            report("PATHFINDER: setup complete in GUI ACTIVE mode.")
            plt.show()

        else:
            report("PATHFINDER: setup complete in GUI INACTIVE mode.")
            out = __redraw_main(None)
            result["path"] = out
            if result["path"] is None:
                plt.close()
            else:
                __event_save(None)
                plt.close()

        if result["path"] is not None:
            pth = result["path"].reshape(-1, 2)
            ret = [True, azimeq_to_polar(pth, img=normed, rlim=40)]
            report(f"PATHFINDER: returning path {ret}")
        else:
            ret = [False, [__generate_conf_output(), __generate_coord_output(), result]]
            log.write(f"PATHFINDER: path not found {ret}")
        if show and noteattrs["text"] not in ["", None]:
            report(f'{filename_from_path(fits_dir)}:\n {noteattrs["text"]}')

        with suppress(Exception):
            ACTIVE_FITS.close()
        return ret


# ------------ QuickPlot Class (for power.py optional plotting) ----------------#
class QuickPlot:

    """Helper class for plotting image arrays in various formats, used in the power.py module when the plotting flag is set."""
    colors = ["#f0f","#0f0","#00f"]
    darkcolors = ["#b0b","#080","#00f"]
    cmaps = [cmr.voltage, cmr.sapphire, cmr.cosmic, cmr.lavender]
    bincmaps = [cmr.guppy, cmr.wildfire, cmr.iceburn]
    titles: ClassVar[dict] = {
        "raw": "Image array in fits file.",
        "limbtrimmed": "Image centred, limb-trimmed.",
        "extracted": "Auroral region extracted.",
        "polar": "Polar projection.",
        "sqr": "ROI",
        "mask": "ROI mask in image space",
        "brojected_full": "Brojected full image.",
        "brojected_roi": "Brojected ROI image.",
    }
    labelpairs: ClassVar[dict] = {
        "pixels": {"xlabel": "pixels", "ylabel": "pixels"},
        "degpixels": {"xlabel": "longitude pixels", "ylabel": "co-latitude pixels"},
        "deg": {"xlabel": "SIII longitude [deg]", "ylabel": ""},
    }

    def __init__(self):
        """Plot image arrays in various formats, used in the power.py module when the plotting flag is set."""
        pass

    def __imshow(self, ax, img, cmap="cubehelix", origin="lower", vlim=(1.0, 1000.0), clabel="Intensity [kR]", fs=12, **kwargs):
        """Helper function to plot an image with a colorbar."""
        if not isinstance(img, (list,tuple)):
            img = [img]
        if not isinstance(cmap, (list,tuple)):
            cmap = [cmap]+self.cmaps#[cmap] * len(img)
        ims = [ax.imshow(i, cmap=cmap[x], origin=origin, vmin=vlim[0], vmax=vlim[1], **kwargs) for x,i in enumerate(img)]
    
        for im in ims:
            cbar = plt.colorbar(pad=0.05, ax=ax, mappable=im)
            cbar.ax.set_ylabel(clabel, fontsize=fs, labelpad=0.05)

    def __imcbar(
        self, ax, img, cmap="cubehelix", origin="lower", vlim=(1.0, 1000.0), clabel="Intensity [kR]", fs=12, pad=0.05,
    ):
        """Helper function to plot an image with a colorbar."""
        im = ax.imshow(img, cmap=cmap, origin=origin, vmin=vlim[0], vmax=vlim[1])
        cbar = plt.colorbar(pad=0.04,fraction=0.046, ax=ax, mappable=im)
        cbar.ax.set_ylabel(clabel, fontsize=fs, labelpad=pad)

    def _plot_(
        self, ax, image, cmap="cubehelix", origin="lower", vlim=(1.0, 1000.0),
    ):  # make a quick-look plot to check image array content:
        """Plot the image array in a given axis."""
        ax.set(title="Image array in fits file.", **self.labelpairs["degpixels"])
        self.__imcbar(ax, image, cmap=cmap, origin=origin, vlim=vlim)
        return ax

    def _plot_raw_limbtrimmed(
        self, ax, image, lons=np.arange(0, 1440, 1), lats=np.arange(0, 720, 1), cmap="cubehelix", vlim=(0.0, 1000.0),
    ):  
        """Plot the raw image array, centred and limb-trimmed."""
        # Quick plot check of the centred, limb-trimmed image:
        ax.set(title="Image centred, limb-trimmed.", **self.labelpairs["degpixels"])
        ax.pcolormesh(lons, lats, np.flip(np.flip(image, axis=1)), cmap=cmap, vmin=vlim[0], vmax=vlim[1])
        return ax

    def _plot_extracted_wcoords(
        self, ax: plt.Axes, image: np.ndarray, cmap: str = "cubehelix", vlim: list = (0.0, 1000.0),
    ) -> plt.Axes:
        """Plot the extracted auroral region with coordinates."""
        ax.set(title="Auroral region extracted.", **self.labelpairs["deg"])
        self.__imcbar(ax, image, cmap=cmap, vlim=vlim)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.set_yticks(ticks=[0 * 4, 10 * 4, 20 * 4, 30 * 4, 40 * 4], labels=["0", "10", "20", "30", "40"])
            ax.set_xticks(ticks=[0 * 4, 90 * 4, 180 * 4, 270 * 4, 360 * 4], labels=["360", "270", "180", "90", "0"])
        return ax

    def _plot_polar_wregions(
        self,
        ax: plt.Axes,
        image: np.ndarray,
        cpath: np.ndarray,
        rho: Iterable[float] = np.linspace(0, 40, num=160),
        theta: Iterable[float] = np.linspace(0, 2 * np.pi, num=1440),
        fs: int = 12,
        cmap: str = "cubehelix",
        vlim: list = (1.0, 1000.0),
        saveto: Optional[str] = None,
        **kwargs
    ) -> plt.Axes:
        """Plot the polar projection of the image with a path overlay."""
        # ==============================================================================
        # make polar projection plot
        # ==============================================================================
        # set up polar coords
        # rho    # colat vector with image pixel resolution steps
        # theta  # longitude vector in radian space and image pixel resolution steps
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            #print(f"Axes projection type: {ax.get_projection()}")
            ax.set(title=f"{kwargs.get("title","Polar Projection")}", theta_zero_location="N", ylim=[0, 40], **self.labelpairs["deg"])
            ax.set_rlabel_position(90)
            ax.set_yticks(ticks=[0, 10, 20, 30, 40], labels=["0$^{\\circ}$", "10$^{\\circ}$", "20$^{\\circ}$", "30$^{\\circ}$", "40$^{\\circ}$"],va="bottom",ha="left",fontsize=10,color="#fffc")
            ax.set_xticklabels(
                ["0", "315", "270", "225", "180", "135", "90", "45"],  # reverse these! ###################
                
                fontsize=fs,
            )
            
            ax.tick_params(axis="x", pad=-0.5)
            ax.fill_between(theta, 0, 40, alpha=0.9, hatch="/", color="#000", edgecolor="#555")
            if isinstance(image, (list,tuple)):
                for i in range(len(image)):
                    cm = ax.pcolormesh(theta, rho, image[i], cmap=cmap, vmin=vlim[0], vmax=vlim[1])
            else:
                cm = ax.pcolormesh(theta, rho, image, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
            if isinstance(cpath, (list,tuple)):
                if isinstance(cpath[0], np.ndarray):
                    colors = kwargs.get("pathcolor",self.colors)
                    names = kwargs.get("pathname", [f"Path {i}" for i in range(len(cpath))]) 
                    for i,cp in enumerate(cpath):
                        dr = [[i[0] for i in cp], [i[1] for i in cp]]
                        ax.plot([np.radians(360 - r) for r in dr[1]], dr[0], color=colors[i], linewidth=1.0, label=names[i])
            else:
                dr = [[i[0] for i in cpath], [i[1] for i in cpath]]
                ax.plot([np.radians(360 - r) for r in dr[1]], dr[0], linewidth=1.0, color=kwargs.get("pathcolor",self.colors[0]), label= kwargs.get("pathname", "Path"))
            # -> OVERPLOT THE ROI IN POLAR PROJECTION HERE. <-
            # Add colourbar: ---------------------------------------------------------------
            cbar = plt.colorbar(ticks=[0.0, 100.0, 500.0, 900.0], pad=0.1,fraction=0.046, mappable=cm, ax=ax)
            cbar.ax.set_yticklabels(["0", "100", "500", "900"], fontsize=10, rotation=90)
            cbar.ax.set_ylabel("Intensity [kR]", fontsize=12)
            
        if saveto is not None:
            plt.savefig(saveto, dpi=100)
        return ax

    

    def _plot_sqr_wregions(
        self,
        ax,
        image,
        cpath,
        testlons=np.arange(0, 360, 0.25),
        testcolats=np.arange(0, 40, 0.25),
        cmap="cubehelix",
        vlim=(1.0, 1000.0),
        **kwargs
    ): 
        """Plot the square region of interest with a path overlay."""
        # # === Plot full image array using pcolormesh so we can understand the masking
        # # process i.e. isolating pixels that fall inside the ROI =======================
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.set(title="ROI", xlabel="SIII longitude [deg]", ylabel="co-latitude [deg]")
            ax.set_xticks(ticks=[0, 90, 180, 270, 360], labels=["360", "270", "180", "90", "0"])
            
            ax.pcolormesh(testlons, testcolats, image, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
            if isinstance(cpath, (list,tuple)):
                if isinstance(cpath[0], np.ndarray):
                    colors = kwargs.get("pathcolor",self.colors)
                    names = kwargs.get("pathname", [f"Path {i}" for i in range(len(cpath))]) 
                    for i,cp in enumerate(cpath):
                        dr = [[i[0] for i in cp], [i[1] for i in cp]]
                        ax.plot([np.radians(360 - r) for r in dr[1]], dr[0], color=colors[i], linewidth=1.0, label=names[i])
            else:
                dr = [[i[0] for i in cpath], [i[1] for i in cpath]]
                ax.plot([np.radians(360 - r) for r in dr[1]], dr[0], linewidth=1.0, color=kwargs.get("pathcolor",self.colors[0]), label= kwargs.get("pathname", "Path"))
        return ax

    def _plot_mask(self, ax, image, loc="ROI"):  # ?
        """Plot the mask in image space."""
        ax.imshow(image, origin="lower")
        ax.set(title=f"{loc} mask in image space", xlabel="longitude pixels", ylabel="co-latitude pixels")
        return ax

    def _plot_brojected(
        self, ax, image, loc="ROI", cmap="cubehelix", origin="lower", vlim=(1.0, 1000.0), saveto=None,
    ):  
        """Plot the brojected image."""
        ax.set(title=f"Brojected {loc} image.", **self.labelpairs["pixels"])
        self.__imcbar(ax, image, cmap=cmap, origin=origin, vlim=vlim)
        if saveto is not None:
            plt.savefig(saveto, dpi=140)
        return ax


def _get_pathfinderhead():
    lines = [
        "₊------------------------------------------------------₊",
        "|                   JAR:VIS Pathfinder                 |",
        "⁺------------------------------------------------------⁺",
        f"(press {" or ".join(PF.HELPKEYS)} for keybindings.)",
    ]
    for line in lines:
        tqdm.write(line)


def extract_conf(header: Header, ignore: list = ()) -> dict:
    """Extract the configuration from the header of a fits file, into a dictionary with unique keys. values like lists are not parsed until loaded, and will still be strings."""
    ignore = [ignore] if isinstance(ignore, str) else ignore
    conf = {}
    for keyword in header:
        if any(keyword.startswith(i) for i in ignore):
            continue
        if keyword not in conf:
            conf[keyword] = header[keyword]
        else:
            conf[keyword + str(len([k for k in conf if k.startswith(keyword)]))] = header[keyword]
    return conf
    # header ===extract_conf===> dict with unique keys ===pathfinder--load_conf===> converts to values

def __output_keys_toterminal():
    tt = [(k, v[2]) for k, v in PF._keybindings.items()]
    maxlenk = max([len(t[0]) for t in tt])
    maxlenv = max([len(t[1]) for t in tt])
    template = f"║ {{k:^{maxlenk+2}}} ║ {{action:<{maxlenv+2}}} ║"
    top = f'╔═{"═"*(maxlenk+2) }═╦═{"═"*(maxlenv+2)      }═╗'
    bottom = f'╚═{"═"*(maxlenk+2) }═╩═{"═"*(maxlenv+2)      }═╝'
    mid = f'╠═{"═"*(maxlenk+2) }═╬═{"═"*(maxlenv+2)      }═╣'
    if PF.TWOCOLS:
        lenh = len(tt) // 2
        tt1 = tt[:lenh]
        tt2 = tt[lenh:]
        sep = "\t"
        while len(tt1) != len(tt2):
            if len(tt1) > len(tt2):
                tt2.append(("", ""))
            elif len(tt1) < len(tt2):
                tt1.append(("", ""))
            else:
                break
        title = template.format(k="Key", action="Action")
        forms = [p + sep + p for p in [top, title, mid]]
        for i in range(len(tt1)):
            forms.append(
                template.format(k=tt1[i][0], action=tt1[i][1])
                + sep
                + template.format(k=tt2[i][0], action=tt2[i][1]),
            )
        forms.append(bottom)
        for f in forms:
            tqdm.write(f)
    else:
        tqdm.write(top)
        tqdm.write(template.format(k="Key", action="Action"))
        tqdm.write(mid)
        for k, action in tt:
            tqdm.write(template.format(k=k, action=action))
        tqdm.write(bottom + sep + bottom)

def b2s(val):
    """if val is odd or true, return 1. if val is even or false, return -1."""
    return (-1)**int(val)
import matplotlib.dates as mdates
import matplotlib as mpl
def power_gif(powerdicts, outdir=fpath("figures/gifs/powercalcs"),fps=3,**kwargs):
    """Generate gifs from a collection of powercalc outputs, without needing to order them manually.

    Args:
        powerdicts (list): List of dictionaries containing the powercalc output.
        outdir (str, optional): Output directory for the gifs. Defaults to fpath("figures/gifs/powercalcs").
        fps (int, optional): Frames per second for the gif. Defaults to 5.
        **kwargs:
                - fullim_cmap (str, optional): Colormap for the full image gif. Defaults to "cubehelix".
                - roi_cmap (str, optional): Colormap for the roi gif. Defaults to "cubehelix".
                - imex_cmap (str, optional): Colormap for the polar path gif. Defaults to "cubehelix".
                - cmap (str, optional): Default colormap for all gifs. Defaults to "cubehelix".

    Returns:
        None

    """
    # input the returned items generated by powercalc as list.
    # sortby datetime, groupby visit.
    # gen gifsfor "fullim", "roi" by array.
    # gen gifs for "imex"/"coords" by plotpolar.
    
    paths= {"fullim":lambda x : f"{outdir}/{x}_brojected_full.gif",
           "roi":lambda x : f"{outdir}/{x}_brojected_roi.gif",
            "imex": lambda x : f"{outdir}/{x}_polar_path.gif",
            "im_b4": lambda x : f"{outdir}/{x}_outline.gif",
            "coords": lambda x : f"{outdir}/{x}_polar_coords.gif",}
    if kwargs.get("consts",False):
        constdict = merge_fdicts(kwargs.get("consts",{}))
        #constdict = {k:{f:constdict[k][f] for f in ["area","power","flux"] if f in constdict[k]} for k in constdict}
    else:
        constdict = {}  # default consts if not provided
    #print(constdict)
    generated = {k:0 for k in paths}
    pb = tqdm(total=len(powerdicts)*len(paths),desc="Generating gifs")
    def update_progress(key, visit=""):
        """Update the progress bar for the given key."""
        nonlocal generated
        generated[key] += 1
        pb.update(1)
        visit = f"[{visit}]" if visit else ""
        pb.set_postfix_str(f"{key}{visit}: {generated[key]}/{len(powerdicts)} |{usage_info()}")

    temp = fpath("temp/power_gif")
    # group by visit
    grouped = merge_fdicts(powerdicts)
    plotter = QuickPlot()
    # generate gif frames
    cleanup =[]

    for visit,pd in grouped.items():
        historics = {f:[[] for l in pd[f]] if isinstance(pd[f][0], (list,tuple)) else [[]] for f in ["area","power", "flux"] if f in pd}
        consts = {"area":pd["area"]} if 'area' in pd else False
        historics["datetime"] = []
        for key in pd:
            if key in paths:
                ensure_dir(outdir)
                ensure_dir(f"{temp}/{key}")
                for i in range(len(pd[key])):
                    if key in ["fullim","roi"]:
                        continue
                        fig,ax = plt.subplots()
                        fig.text(
                    0.01, 0.01, pd["datetime"][i].strftime("%Y-%m-%d %H:%M:%S"),
                 ha='left', va='bottom', fontsize=12, color='black', transform=fig.transFigure,zorder=100)
                        plotter._plot_brojected(ax,pd[key][i], loc=key, cmap=kwargs.get(f"{key}_cmap",kwargs.get("cmap","cubehelix")), saveto=f"{temp}/{key}/{i}.png")
                        plt.close(fig)
                        update_progress(key)
                        #//pb.set_postfix_str(f"{visit}: {key} {i}/{len(pd[key])}|{usage_info()}")
                    elif key in ["imex","im_b4"]:
                        continue
                        fig,ax = plt.subplots(subplot_kw={"projection":"polar"})
                        fig.text(
                    0.01, 0.01, pd["datetime"][i].strftime("%Y-%m-%d %H:%M:%S"),
                 ha='left', va='bottom', fontsize=12, color='black', transform=fig.transFigure,zorder=100)
                        plotter._plot_polar_wregions(ax,pd[key][i],pd["coords"][i],saveto=f"{temp}/{key}/{i}.png",cmap=kwargs.get(f"{key}_cmap",kwargs.get("cmap","cubehelix")), title=f"Polar Projection of {visit}/{i}", time=pd["datetime"][i])
                        plt.close(fig)
                        
                        update_progress(key)
                        #// pb.set_postfix_str(f"{visit}: {key} {i}/{len(pd[key])} |{usage_info()}")
                    # add annotation just below title with the datetime 
                    
                    
                    
                    


                    elif key in ["coords"]: # using this as a signal to generate this gif, doesnt specifically need coords
                        with plt.rc_context({'font.size': 12}):
                            fig = plt.figure(figsize=[12*ratio for ratio in (1,(9/16))])# wspace=0.05,hspace=0.05,left=0.02, right=0.98, top=0.98, bottom=0.02)
                            axlabs = {"area":"Area [$ 10^{9} km^2$]"  ,"power":"Power [$GW$]", "flux":"Flux [$10^{-9} GW/km^2$]"}
                            n_ax = len(axlabs)
                            rem = 0.25
                            diff = rem / n_ax
                            
                            
                            
                            grid = fig.add_gridspec(n_ax, 2, wspace=0.1, hspace=0.1,left=0.05, right=0.9, top=0.98, bottom=0.05)
                            # main plot over whole of col 0, 3 smaller plots in col 1 rows 0,1,2
                            ax = fig.add_subplot(grid[:, 1], projection="polar")
                            axs = [
                                fig.add_subplot(grid[0, 0]),] #area
                                
                            axs.extend([fig.add_subplot(grid[1, 0]), #power, #flux
                                fig.add_subplot(grid[2, 0])]) #flux
                            for ix,axj in enumerate(axs):
                                pos = axj.get_position()
                                # adjust axes positions to make them smaller and get space for the legend
                                if ix == n_ax -1:
                                    xywh = (pos.xmin+0.05,pos.ymin,pos.width-0.05,rem)
                                    # remaining space for the legend, aligned to the margins of the axes
                                axj.set_position((pos.xmin+0.05,pos.ymin+(ix)*diff ,pos.width-0.05,pos.height-diff),which="both")
                            
                            ax.text(0.5, -0.2, pd["datetime"][i].strftime("%Y-%m-%d %H:%M:%S"),
                                ha='center', va='top', fontsize=12, color='black', transform=ax.transAxes,zorder=100)
                            ax.text(0.5, 1.1, f"Sample Results for Visit {visit} (obs {i+1})",
                                ha='center', va='bottom', fontsize=16, color='black', transform=ax.transAxes,zorder=100)
                            # update the 'historical' data (set of series of all plotted values so far), value is a list containing each series 
                            for k in ["area", "power", "flux",]:
                                if k in pd:
                                    if isinstance(pd[k][i], (list, tuple)):
                                        for j, v in enumerate(pd[k][i]):
                                            historics[k][j].append(v)
                                    else:
                                        historics[k][0].append(pd[k][i])
                            historics["datetime"].append(pd["datetime"][i])
                            for j, (axj, title) in enumerate(zip(axs, axlabs.values())):
                                axj.set_ylabel(title, fontsize=16)
                            locs = [(ht-historics["datetime"][0]).total_seconds()/60 for ht in historics["datetime"]]
                            labels = ["Resample using Regenerated Path", "Resample using Coadded Path"]
                            #//labels2 = ["Regenerated-Resampled Deviation","Resampled-Const Deviation"]
                            for j,(axj, hist,exp) in enumerate(zip(axs, axlabs,  [1e-9,1,1e9])):
                                    #//taxj = axj.twinx()
                                    lines = [] # grab the last axes plots to use in the legend
                                    for m,h in enumerate(historics[hist]):
                                        if len(h) > 0:
                                            lines.append(axj.plot(locs, [hx*exp for hx in h], label=f"{labels[m]}",color=plotter.darkcolors[m]))
                                    if constdict and hist in constdict[visit]:
                                        lines.append(axj.plot(locs, [constdict[visit][hist][0]*exp for _ in locs], label="Coadded Value", color="#00f",linestyle="--", linewidth=1, ))
                                        # this is if we wanted to plot deviations:
                                        #// diff = [h[jx]-historics[hist][1][jx] for jx in range(len(h))] if m == 0 else diff = [h[jx]-constdict[visit][hist][0] for jx in range(len(h))]
                                        #// lines.append(taxj.plot(locs, [di*exp for di in diff], label=f"{labels2[m]}", color=plotter.darkcolors[m], linestyle="--"))
                                          
                            for axj in axs:
                                axj.xaxis.set_major_formatter(mpl.ticker.NullFormatter())
                                # set min fontsizes to 10 for all axes
                                axj.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=10, prune="both", integer=True, steps=[1,2,3,5,10]))
                                axj.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(base=1))
                                axj.tick_params(axis="x",which="minor", length=2, width=1, color="black")
                                apply_plot_defaults(axj, fig, day_of_year=False, visits=False)
                                axj.tick_params(axis="both", which="major", labelsize=10,  color="black")
                                # format as integer minutes:
                            axs[2].xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
                            axs[2].set_xlabel("Time (mins)")
                               # axj.tick_params(labelsize=10)
                            fig.legend(
                                handles=[l[0] for l in lines],
                                #labels=labels+labels2,
                                loc="lower left",
                                bbox_to_anchor= xywh,
                                ncol=2,
                                fontsize=11,
                                frameon=False,
                                fancybox=False,

                            )
                            plt.close(fig)

                            plotter._plot_polar_wregions(ax,pd["im_b4"][i],pd["coords"][i],saveto=f"{temp}/{key}/{i}.png",cmap=kwargs.get(f"{key}_cmap",kwargs.get("cmap","cubehelix")), title="", time=pd["datetime"][i])

                        update_progress(key)
                       
                    #//pb.update(1)
                    #//pb.set_postfix_str(f"{visit}: {key} {i}/{len(pd[key])} |{usage_info()}")

                if generated[key] > 0:
                    files = [f"{temp}/{key}/{i}.png" for i in range(len(pd[key]))]
                    cleanup.extend(files)
                    pb.set_postfix_str(f"{visit}: {key} gifgen|{usage_info()}")
                    with imageio.get_writer(paths[key](visit if key != "coords" else f"_{visit}"), mode="I",fps=fps) as writer: # conditional just to save the good copies atm
                        for file in files:
                            writer.append_data(imageio.imread(file))
                    # ensure all the files are closed and out of memory
                    with suppress(Exception):
                        del writer
        if constdict:
            
            cd = constdict[visit]
            fig,ax = plt.subplots(subplot_kw={"projection":"polar"})
            fig.text(
                    0.01, 0.01, cd["datetime"][0].strftime("%Y-%m-%d %H:%M:%S"),
                 ha='left', va='bottom', fontsize=12, color='black', transform=fig.transFigure,zorder=100)
            plotter._plot_polar_wregions(ax,cd["im_b4"][0],cd["coords"][0],saveto=f"{outdir}/coadded_polar_{visit}.png",cmap=kwargs.get("cmap",kwargs.get("cmap","cubehelix")), title=f"Sample Path from visit {visit}", time=cd["datetime"])
            

            dict(origin="lower", vlim=(1.0, 1000.0), clabel="Intensity [kR]", fs=12, pad=0.05)
            cmp = LinearSegmentedColormap.from_list("pinkonly", [plotter.colors[0] for _ in range(256)])
            fig,ax = plt.subplots()
            fig.text(0.01, 0.01, cd["datetime"][0].strftime("%Y-%m-%d %H:%M:%S"),
                 ha='left', va='bottom', fontsize=12, color='black', transform=fig.transFigure,zorder=100)
            ax.set(title=f"Brojected (Back-Projected) image for visit {visit}.", **plotter.labelpairs["pixels"])
            im = ax.imshow(cd['fullim'][0], cmap=kwargs.get("fullim_cmap",kwargs.get("cmap","cubehelix")), origin="lower", vmin=1.0, vmax=1000.0)
            cbar = plt.colorbar(pad=0.04,fraction=0.046, ax=ax, mappable=im)
            cbar.ax.set_ylabel("Intensity [kR]", fontsize=12, labelpad=0.05)
            im = ax.imshow(np.where(cd['roi'][0]!=0,1.,0.), cmap=cmp, origin="lower", vmin=0, vmax=2, alpha=np.where(cd['roi'][0]>1,1.,0.))
            fig.savefig(f"{outdir}/coadded_fullim_{visit}.png", dpi=140)
            
            plt.close(fig)     
    pb.set_description("Cleaning up")
    # cleanup
    for file in cleanup:
        with suppress(Exception):
            os.remove(file)
    for key in paths:
        with suppress(Exception):
            os.rmdir(f"{temp}/{key}")
    pb.close()
