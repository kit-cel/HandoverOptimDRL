"""Utility functions for the project."""

import csv
import os
import re
from typing import Any

import numpy as np
import pandas as pd


TRAIN_SPEEDS = (30, 50)  # Speeds in km/h used for training (Sec. V)


def holdout_filter(
    rsrp_filenames: list[str],
    sinr_filenames: list[str],
    speeds: list[int],
    holdout_mod: int,
    keep: str,
) -> tuple[list[str], list[str], list[int]]:
    """
    Split traces into training traces and held-out test traces.

    A trace at a training speed (TRAIN_SPEEDS) is held out if its uid % holdout_mod == 0.
    Traces at other speeds are never trained on and always count as test traces.

    Parameters
    ----------
    rsrp_filenames, sinr_filenames : list[str]
        Filenames as returned by filenames_speed_filter.
    speeds : list[int]
        Speed of each trace.
    holdout_mod : int
        Hold out every holdout_mod-th trace; 0 disables the split.
    keep : str
        "train" returns the training traces, "test" the held-out traces.

    Returns
    -------
    tuple[list[str], list[str], list[int]]
        Kept RSRP filenames, SINR filenames, and speeds.
    """
    if holdout_mod <= 0:
        return rsrp_filenames, sinr_filenames, speeds
    out: tuple[list[str], list[str], list[int]] = ([], [], [])
    for rf, sf, sp in zip(rsrp_filenames, sinr_filenames, speeds):
        uid = int(re.search(r"_(\d+)\.mat$", rf).group(1))
        is_test = (sp not in TRAIN_SPEEDS) or (uid % holdout_mod == 0)
        if (keep == "test") == is_test:
            out[0].append(rf)
            out[1].append(sf)
            out[2].append(sp)
    return out


def filenames_speed_filter(
    rsrp_filenames: list[str],
    sinr_filenames: list[str],
    use_speed_list: list[int],
) -> tuple[list[str], list[str], list[int]]:
    """
    Return sorted, speed-filtered RSRP- and SINR-filenames together with their speeds.
    Only pairs that exist **in both** input lists and whose speed is contained in
    ``use_speed_list`` are kept.

    Parameters
    ----------
    rsrp_filenames : list[str]
        List of RSRP filenames.
    sinr_filenames : list[str]
        List of SINR filenames.
    use_speed_list : list[int]
        List of speeds to use.

    Returns
    -------
    tuple[list[str], list[str], list[int]]
        Filtered RSRP filenames, SINR filenames, and speeds.
    """

    def _parse_key(fname: str) -> tuple[int, int]:
        m = re.search(r"_(\d+)kmh_(\d+)\.mat$", fname)
        if not m:
            raise ValueError(f"Filename does not match expected pattern: {fname}")
        speed, uid = map(int, m.groups())
        return speed, uid

    rsrp_dict = {_parse_key(f): f for f in rsrp_filenames}
    sinr_dict = {_parse_key(f): f for f in sinr_filenames}

    common_keys = [
        key for key in rsrp_dict.keys() & sinr_dict.keys() if key[0] in use_speed_list
    ]
    common_keys.sort(key=lambda k: (k[0], k[1]))

    rsrp_out = [rsrp_dict[k] for k in common_keys]
    sinr_out = [sinr_dict[k] for k in common_keys]
    speeds = [k[0] for k in common_keys]

    return rsrp_out, sinr_out, speeds


def get_sync_state(sinr_db: float, q_in_db: float, q_out_db: float):
    """
    Check if the SINR is within the QoS thresholds.

    Parameters
    ----------
    sinr_db : float
        SINR in dB.
    q_in_db : float
        Upper QoS threshold in dB. Indicates in-sync.
    q_out_db : float
        Lower QoS threshold in dB. Indicates out-of-sync.

    Returns
    -------
    int
        State of the SINR. 1: out-of-sync, 2: in hysteresis, 3: in-sync.
    """
    if sinr_db < q_out_db:
        return 1
    if sinr_db < q_in_db:
        return 2
    return 3


def clipnorm(ins: np.ndarray, clip_l: float, clip_h: float) -> np.ndarray:
    """
    Clip and normalize the input values.

    Parameters
    ----------
    ins : np.ndarray
        Input values.
    clip_l : float
        Lower clipping value.
    clip_h : float
        Upper clipping value.

    Returns
    -------
    np.ndarray
        Normalized values between 0 and 1.
    """
    outs = np.clip(ins, clip_l, clip_h)
    return (outs - clip_l) / (clip_h - clip_l)


def mwatt_to_dbm(mwatt: float | np.ndarray) -> float | np.ndarray:
    """
    Convert mW to dBm.

    Parameters
    ----------
    mwatt : float | np.ndarray
        Power in mW.

    Returns
    -------
    float | np.ndarray
        Power in dBm.
    """
    return 10 * np.log10(mwatt)


def dbm_to_mwatt(dbm: float | np.ndarray) -> float | np.ndarray:
    """
    Convert dBm to mW.

    Parameters
    ----------
    dbm : float | np.ndarray
        Power in dBm.

    Returns
    -------
    float | np.ndarray
        Power in mW.
    """
    return np.power(10, dbm / 10)


def get_result_container(speeds: list[int]) -> dict:
    """
    Get the result container for additional statistics.

    Parameters
    ----------
    speeds : list[int]
        List of speeds.

    Returns
    -------
    dict
        Result container.
    """
    bs_idxs = {}
    ho_idxs = {}
    rlf_idxs = {}
    sinr_connected = {}
    sinr_max = {}
    n_ho = {}
    n_pp = {}
    n_rlf = {}
    sinr_at_ho_exe_pcell = []
    sinr_after_ho_exe_tcell = []
    for speed in speeds:
        bs_idxs[speed] = []
        ho_idxs[speed] = []
        rlf_idxs[speed] = []
        sinr_connected[speed] = []
        sinr_max[speed] = []
        n_ho[speed] = []
        n_pp[speed] = []
        n_rlf[speed] = []

    res_dict = {
        "bs_idxs": bs_idxs,
        "ho_idxs": ho_idxs,
        "rlf_idxs": rlf_idxs,
        "sinr_connected": sinr_connected,
        "sinr_max": sinr_max,
        "n_ho": n_ho,
        "n_pp": n_pp,
        "n_rlf": n_rlf,
        "sinr_at_ho_exe_pcell": sinr_at_ho_exe_pcell,
        "sinr_after_ho_exe_tcell": sinr_after_ho_exe_tcell,
    }
    return res_dict


def print_statistics(stat_dict: dict[str, int | float]) -> None:
    """
    Print statistics.

    Parameters
    ----------
    stat_dict : dict[str, int | float]
        Dictionary containing the statistics.
    """
    params = [
        "Parameter",
        "Num BS",
        "Num samples",
        "",
        "Mean SINR",
        "Variance SINR",
        "Median SINR",
        "Q1 SINR",
        "Q3 SINR",
        "",
        "Max capacity",
        "Achieved capacity",
        "Total time",
        "Connected time",
        "",
        "# HO prep started",
        "# HO prep terminated",
        "# HO prep completed",
        "# HO prep aborted",
        "# HO prep failed",
        "# HO prep error",
        "",
        "# HO exe started",
        "# HO exe terminated",
        "# HO exe completed",
        "# HO exe aborted",
        "# HO exe failed",
        "# HO exe error",
        "",
        "# RLF",
        "# RLF rate",
        "# PP",
        "# PP rate",
    ]
    values = [
        "Value",
        f"{stat_dict['num_base_stations']}",
        f"{stat_dict['num_samples']}",
        "",
        f"{stat_dict['mean_sinr']:.3f} dB",
        f"{stat_dict['variance_sinr']:.3f} dB^2",
        f"{stat_dict['median_sinr']:.3f} dB",
        f"{stat_dict['q1_sinr']:.3f} dB",
        f"{stat_dict['q3_sinr']:.3f} dB",
        "",
        f"{stat_dict['max_spectral_eff']:.3f} bits/s/Hz",
        f"{stat_dict['spectral_eff']:.3f} bits/s/Hz |"
        + f" {100 * stat_dict['spectral_eff'] / stat_dict['max_spectral_eff']:.3f}%",
        f"{stat_dict['total_time']} samples",
        f"{stat_dict['connected_time']} samples |"
        + f" {100 * stat_dict['connected_time'] / stat_dict['total_time']:.3f}%",
        "",
        f"{stat_dict['num_ho_prep_started']}",
        f"{stat_dict['num_ho_prep_terminated']}",
        f"{stat_dict['num_ho_prep_completed']}",
        f"{stat_dict['num_ho_prep_aborted']}",
        f"{stat_dict['num_ho_prep_failed']}",
        f"{stat_dict['num_ho_prep_error']}",
        "",
        f"{stat_dict['num_ho_exe_started']}",
        f"{stat_dict['num_ho_exe_terminated']}",
        f"{stat_dict['num_ho_exe_completed']}",
        f"{stat_dict['num_ho_exe_aborted']}",
        f"{stat_dict['num_ho_exe_failed']}",
        f"{stat_dict['num_ho_exe_error']}",
        "",
        f"{stat_dict['num_rlf']}",
        f"{100 * stat_dict['rlf_rate']:.3f}%",
        f"{stat_dict['num_pp']}",
        f"{100 * stat_dict['pp_rate']:.3f}%",
    ]
    tab = list(zip(params, values))
    max_param_len = max(len(row[0]) for row in tab)

    print("\nResults\n---------------------------------")
    for row in tab:
        print(f"{row[0]:<{max_param_len}}: {row[1]}")


def print_aggregated_stats(stats: dict):
    """
    Print statistics.

    Parameters
    ----------
    stats : dict
        Dictionary containing the aggregated statistics.
    """
    params = [
        "PARAMETERS",
        "Num datasets",
        "",
        "Avg relative rate (total)",
        "",
        "Speed",
        "Avg relative rate",
        "Avg PP prob",
        "Avg RLF prob",
        "",
        "Avg # HO prep started",
        "Avg # HO prep terminated",
        "Avg # HO prep completed",
        "Avg # HO prep aborted",
        "Avg # HO prep failed",
        "Avg # HO prep error",
        "",
        "Avg # HO exe started",
        "Avg # HO exe terminated",
        "Avg # HO exe completed",
        "Avg # HO exe aborted",
        "Avg # HO exe failed",
        "Avg # HO exe error",
    ]
    values = [
        "VALUES",
        f"{len(stats['spectral_eff'])}",
        "",
        f"{np.mean(stats["r_rel"]):6.3f} %",
        "",
        (
            f"[{"".join([f"{speed:6d}, " for speed in stats['speed']])}] km/h"
            if len(stats["speed"]) > 1
            else f"{stats["speed"][0]:6d} km/h"
        ),
        (
            f"[{"".join([f"{100*r_rel:6.3f}, " for r_rel in stats['r_rel']])}] %"
            if len(stats["r_rel"]) > 1
            else f"{100*stats['r_rel'][0]:6.3f} %"
        ),
        (
            f"[{"".join([f"{100*pp_prob:6.3f}, " for pp_prob in stats['mean_pp_rate']])}] %"
            if len(stats["mean_pp_rate"]) > 1
            else f"{100*stats['mean_pp_rate'][0]:6.3f} %"
        ),
        (
            f"[{"".join([f"{100*rlf_prob:6.3f}, " for rlf_prob in stats['mean_rlf_rate']])}] %"
            if len(stats["mean_rlf_rate"]) > 1
            else f"{100*stats['mean_rlf_rate'][0]:6.3f} %"
        ),
        "",
        f"{np.mean(stats['num_ho_prep_started']):5.2f}",
        f"{np.mean(stats['num_ho_prep_terminated']):5.2f}",
        f"{np.mean(stats['num_ho_prep_completed']):5.2f}",
        f"{np.mean(stats['num_ho_prep_aborted']):5.2f}",
        f"{np.mean(stats['num_ho_prep_failed']):5.2f}",
        f"{np.mean(stats['num_ho_prep_error']):5.2f}",
        "",
        f"{np.mean(stats['num_ho_exe_started']):5.2f}",
        f"{np.mean(stats['num_ho_exe_terminated']):5.2f}",
        f"{np.mean(stats['num_ho_exe_completed']):5.2f}",
        f"{np.mean(stats['num_ho_exe_aborted']):5.2f}",
        f"{np.mean(stats['num_ho_exe_failed']):5.2f}",
        f"{np.mean(stats['num_ho_exe_error']):5.2f}",
    ]
    tab = list(zip(params, values))
    max_param_len = max(len(row[0]) for row in tab)

    print("\nAggregated Results\n---------------------------------")
    for row in tab:
        print(f"{row[0]:<{max_param_len}}: {row[1]}")


def write_to_csv(
    file_path: str, data_dict: dict[str, list[Any]], delimiter: str = ";"
) -> None:
    """Write data to a CSV file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    header = data_dict.keys()
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, delimiter=delimiter)
        writer.writeheader()

        lens = [len(v) for v in data_dict.values()]
        if len(set(lens)) != 1:
            raise ValueError("Dictionary contains lists of different lengths.")
        for i in range(lens[0]):
            row = {key: data_dict[key][i] for key in header}
            writer.writerow(row)


def load_metrics(csv_path: str) -> pd.DataFrame:
    """Load metrics from CSV."""
    df = pd.read_csv(csv_path, sep=";")

    required_cols = {"speed", "r_rel", "mean_pp_rate", "mean_rlf_rate"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    return df
