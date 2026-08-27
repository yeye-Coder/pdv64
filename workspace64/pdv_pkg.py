#lhq_202600827

# ~ lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ source ~/tf214_conv/bin/activate
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$

# Auto trigger level: "alternate_mode"
# resample_for_prpd: "no_of_cluster" (no-of-cluster): 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301

# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ ./gobloblinux64 -v
# ~ Build Version: PD-NTU-Y4 2025-06-04T02:44:29+0000
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ 

# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ ./pdvdaq -v
	# ~ Version: pdvdaq25014x8c_v4ca_ETH_2026-8-3
	# ~ Version notes Pdvigil DAQ program for:
	# ~ - Hardware model: Ax8c_B260301+D25014v260301
	# ~ - IP core version: v4ca_2026-8-3
	# ~ - SBC model: Raspberry Pi
	# ~ - OS: Brookworm 64-bit
# ~ (tf214_conv) lhq@hongqun-HP-ZBook-Studio-15-6-inch-G8-Mobile-Workstation-PC:~/pdv64/workspace64$ 

# kmeans_n_win_ampl_clustering() is implemented
# prpd_correction() is implemented
# 
# #ai000-#ai015 are used to denote functions in lhq_ai_TF_pkg.py
# #pkg000-#pkg032 are used to denote the functions in pdv_pkg.py

# pdv_pkg import csv_txt_array_write, csv_txt_array_read from lhq_ai_TF_pkg.py

import os
import sys
import glob
import subprocess
import time
import datetime
import json, re
import fnmatch
import numpy as np
import csv
import stat
import shutil
from io import StringIO
from typing import Tuple, List
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import socket
import errno

import matplotlib.pyplot as plt

import traceback   # at the top of your file, with your other imports

from scipy import stats

from pdv_config import * 

sys.path.append(ai_dir)
from lhq_ai_TF_pkg import tf_pd_predict, class_labels #, csv_txt_array_write, csv_txt_array_read

class RestartProgram(Exception):
    """Signal that mr_main.py should restart cleanly."""
    pass

# LHQ_20260615 Add jjs_str to first line of sensor-ai-cluster.json; Add setting.json to the back of sensor-ai-cluster.json
# LHQ_20260615 BEGIN ################################################### 
def json_add_str_and_extend( #pkg024
                    json_file_path, 
                    str_add, 
                    json_file_to_be_extended_path):
    # Read existing JSON content of the main file
    with open(json_file_path, 'r') as f:
        existing_data = json.load(f)
    
    # Read the JSON content to be appended
    with open(json_file_to_be_extended_path, 'r') as f:
        extension_data = json.load(f)
    
    # Step 1: Create new dict with sensor_ai_alarm_str as first key
    new_data = {"sensor_ai_alarm_str": str_add}
    new_data.update(existing_data)
    
    # Step 2: Add the second file's content as a nested block under "settings"
    new_data["settings"] = extension_data
    
    # Write back to file
    with open(json_file_path, 'w') as f:
        json.dump(new_data, f, indent=4)
# LHQ_20260615 END ##################################################### 


from scipy.signal import find_peaks
def _get_envelope_indices(waveform_data):
    """
    TO BE USED FOR "resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3)"
    Returns peak_indices and valley_indices using find_peaks on both
    the signal and its negation, with edge points always included so
    the envelope anchors at both ends.
    """
    n = len(waveform_data)
    local_max = np.max(np.abs(waveform_data))
    prominence = local_max * 0.01 if local_max > 0 else 0.0

    raw_peaks, _ = find_peaks(waveform_data, prominence=prominence)
    peak_indices = np.unique(np.concatenate(([0], raw_peaks, [n - 1])))

    raw_valleys, _ = find_peaks(-waveform_data, prominence=prominence)
    valley_indices = np.unique(np.concatenate(([0], raw_valleys, [n - 1])))

    return peak_indices, valley_indices
def _find_initial_major_rise_x(x_indices, y_values, threshold_fraction=0.3):
    """
    Find the x-position (interpolated midpoint) of the FIRST upward step
    in y_values (sampled at x_indices) that exceeds threshold_fraction of
    the total positive range of the polyline.

    Returns the midpoint sample index of that first major rising step,
    or None if no such step is found.
    """
    if len(y_values) < 2:
        return None

    diffs = np.diff(y_values)
    total_rise = np.max(y_values) - np.min(y_values)
    if total_rise <= 0:
        return None

    threshold = threshold_fraction * total_rise

    for i, d in enumerate(diffs):
        if d >= threshold:
            return (x_indices[i] + x_indices[i + 1]) / 2.0

    return None
def _compute_sign(waveform_data, threshold_fraction=0.3):
    """
    Determines the sign for a single waveform's prpd peak value.

    Logic mirrors the circular indicator in the GUI:
      - 'red'   indicator  →  positive sign  (+1)
      - 'green' indicator  →  negative sign  (-1)
      - 'gray'  indicator  →  positive sign  (+1, fallback)

    The indicator colour is determined by comparing the initial major rise
    of the amber polyline (flipped valley envelope) vs the red polyline
    (peak envelope):
      - Amber leads red  →  green indicator  →  negative sign
      - Amber lags red   →  red indicator    →  positive sign
    """
    peak_indices, valley_indices = _get_envelope_indices(waveform_data)

    if len(peak_indices) < 2 or len(valley_indices) < 2:
        return +1  # gray fallback

    # Red polyline: peak envelope
    peak_values = waveform_data[peak_indices]
    mid_red = _find_initial_major_rise_x(peak_indices, peak_values,
                                         threshold_fraction)

    # Amber polyline: vertically flipped valley envelope
    amber_values = -waveform_data[valley_indices]
    mid_amber = _find_initial_major_rise_x(valley_indices, amber_values,
                                           threshold_fraction)

    if mid_red is None or mid_amber is None:
        return +1  # gray fallback

    # Amber leads red  →  green indicator  →  negative sign
    # Amber lags red   →  red indicator    →  positive sign
    return -1 if mid_amber < mid_red else +1
def resample_for_prpd_envelope( #pkg021
                        waveform, 
                        prpd, 
                        threshold_fraction=0.3):
    """
    Recomputes prpd[:,0] (peak amplitude with sign) for each waveform.

    Parameters
    ----------
    waveform : np.ndarray, shape (n, 256)
        n waveforms each with 256 samples.
    prpd : np.ndarray, shape (n, 2) or (n, 3)
        prpd[:,0]  peak value   (will be overwritten)
        prpd[:,1]  phase angle  (unchanged)
        prpd[:,2]  optional, ignored and unchanged
    threshold_fraction : float, optional
        Fraction of polyline range used to detect the initial major rise.
        Default is 0.3 (30%). Increase to require a larger rise before
        triggering; decrease to be more sensitive.

    Returns
    -------
    prpd_out : np.ndarray, same shape as prpd
        Copy of prpd with prpd_out[:,0] updated:
          amplitude = max(abs(waveform[i,:]))
          sign      = +1 if red indicator (amber lags red)
                      -1 if green indicator (amber leads red)
    """
    if waveform.shape[0] != prpd.shape[0]:
        raise ValueError(
            f"waveform and prpd must have the same number of rows. "
            f"Got waveform: {waveform.shape[0]}, prpd: {prpd.shape[0]}."
        )

    prpd_out = prpd.copy().astype(float)

    for i in range(waveform.shape[0]):
        w = waveform[i, :]
        amplitude = np.max(np.abs(w))
        sign = _compute_sign(w, threshold_fraction=threshold_fraction)
        prpd_out[i, 0] = sign * amplitude

    return prpd_out

def trigger_value_detect( #pkg011
        prpd_path="prpd.csv",       # input prpd.csv (n,3) or (2,n)
        y_value=0.5,                 # the x-value of blue curve at y equals y_value will be the trigger_value
        debug=True                   # True: show the graph
        ):
    """
    Detect the trigger value from PRPD data by finding the x-value on the
    empirical CDF at a specified y (cumulative probability) value.

    Parameters:
    prpd_path (str): Path to the PRPD CSV file (can be (n,3) or (2,n), comma or tab separated)
                     Handles both quoted and unquoted values
    y_value (float): The cumulative probability level (0 to 1) at which to read
                     the x-value from the CDF. e.g. 0.5 returns the median.
    debug (bool): If True, plot graph and print results; if False, only return trigger_value

    Returns:
    float: The trigger value (x on the blue CDF curve at the specified y_value)
    """

    def prpd_csv_read(prpd_path):
        """
        Read PRPD CSV file and return the first column/row as a 1D array.
        Automatically detects whether the file is:
        - (n, 3) format with comma delimiter -> returns column 0
        - (2, n) format with tab delimiter -> returns row 0
        Handles both quoted and unquoted CSV formats

        Parameters:
        prpd_path (str): Path to the CSV file

        Returns:
        numpy.ndarray: 1D array containing the data
        """
        with open(prpd_path, 'r') as f:
            lines = f.readlines()

        first_line = lines[0].strip()
        is_quoted = first_line.startswith('"') and first_line.endswith('"')

        if is_quoted:
            if debug:
                print("Detected quoted CSV format")

            processed_lines = []
            delimiter = None

            for line in lines:
                line = line.strip()
                if line:
                    if line.startswith('"') and line.endswith('"'):
                        line = line[1:-1]

                    if delimiter is None:
                        if '\t' in line:
                            delimiter = '\t'
                        elif ',' in line:
                            delimiter = ','
                        else:
                            delimiter = ','

                    values = [float(x.strip()) for x in line.split(delimiter) if x.strip()]
                    processed_lines.append(values)

            prpd = np.array(processed_lines)

        else:
            if debug:
                print("Detected unquoted CSV format")

            if '\t' in first_line:
                delimiter = '\t'
            elif ',' in first_line:
                delimiter = ','
            else:
                delimiter = ','

            prpd = np.loadtxt(prpd_path, delimiter=delimiter)

        rows, cols = prpd.shape

        if rows > cols:
            a = prpd[:, 0]
            if debug:
                print(f"Detected format: ({rows}, {cols}) - extracting column 0")
        else:
            a = prpd[0, :]
            if debug:
                print(f"Detected format: ({rows}, {cols}) - extracting row 0")

        return a

    # Read the data
    if debug:
        print(f"Reading data from: {prpd_path}")
    a = prpd_csv_read(prpd_path)

    # Get total number of samples
    n = len(a)

    # Get absolute values and sort smallest to largest
    a_sort = np.sort(np.abs(a))

    # Calculate the cumulative distribution (y-axis)
    y_values = np.arange(1, n + 1) / n

    # Find the index where y_values first reaches or exceeds the requested y_value
    idx = np.searchsorted(y_values, y_value)

    # Clamp to valid range
    idx = np.clip(idx, 0, n - 1)

    # The trigger value is the x on the blue curve at that index
    trigger_value = a_sort[idx]

    if debug:
        print(f"\ny_value requested : {y_value}")
        print(f"Closest y achieved: {y_values[idx]:.6f}")
        print(f"Trigger value (x) : {trigger_value:.6f}")

        plt.figure(figsize=(10, 6))
        plt.plot(a_sort, y_values, 'b-', linewidth=2, label='Original CDF')

        # Mark the trigger point on the blue curve
        plt.plot(trigger_value, y_values[idx], 'go', markersize=10, markeredgewidth=2,
                 markerfacecolor='none',
                 label=f'Trigger point: x={trigger_value:.6f}, y={y_values[idx]:.4f}')

        # Draw dashed reference lines to the axes
        plt.axhline(y=y_values[idx], color='gray', linestyle='--', linewidth=1, alpha=0.7)
        plt.axvline(x=trigger_value, color='gray', linestyle='--', linewidth=1, alpha=0.7)

        plt.xlabel('Value of a_sort', fontsize=12)
        plt.ylabel('Accumulated number of samples / n', fontsize=12)
        plt.title('Cumulative Distribution of Sorted Absolute Values', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, np.max(a_sort))
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig("auto_trigger_detection.png", dpi=300, bbox_inches='tight')
        plt.show()

    return trigger_value

from pathlib import Path
import shutil


def copy_history_data( #pkg000
    source_path="/home/mr/workspace64/ch1",
    destination_path="/home/mr/history_data/ch1",
    deletion=False
):
    source_dir = Path(source_path)
    destination_dir = Path(destination_path)

    # Check source directory
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    # Create destination directory if needed
    destination_dir.mkdir(parents=True, exist_ok=True)

    # If deletion=True, delete all existing files/folders in destination
    if deletion:
        for item in destination_dir.iterdir():
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)

    # Files to skip
    excluded_files = {"meta.json", "settings.json"}

    # Copy files from source to destination
    for item in source_dir.iterdir():
        if not item.is_file():
            continue

        if item.name in excluded_files:
            continue

        target_file = destination_dir / item.name

        # If deletion=False and file already exists, create name_0, name_1, ...
        if not deletion and target_file.exists():
            stem = item.stem
            suffix = item.suffix
            index = 0

            while True:
                new_name = f"{stem}_{index}{suffix}"
                new_target = destination_dir / new_name
                if not new_target.exists():
                    target_file = new_target
                    break
                index += 1

        shutil.copy2(item, target_file)

    print(f"History data copied from {source_dir} to {destination_dir}")


# To be called in 'main()' of '*_main_*.py'
# rev_20250923
def ch_process( #pkg005             # function for processing a channel's data acquisation and data uploading;
        ch_name="ch1",              # which channel is being processed
        upload_type="-uploaddata"   # Tell gobloblinux64 to -uploaddata
        ):
    channel_no = int(''.join(filter(str.isdigit, ch_name))) # Using digits in ch_name to form a string, e.g. '1'
    run_dir=bin_dir         # f"/{home_user}/workspace64": dir for vedor executable					
    source_dir=data_dir     # f"/{home_user}/workspace64/data", data dir for all channels to hold the acquired waveform.csv and prpd.csv
    destination_dir=f"/{home_user}/workspace64/{ch_name}" # data dir for individual channels
    filename_prpd=f"{ch_name}_prpd.csv" # e.g. 'ch1_prpd.csv'
    filename_waveform=f"{ch_name}_waveform.csv" # e.g. 'ch1_waveform.csv'
    filename_result=f"{ch_name}_result.json" # e.g. 'ch1_result.json'
    
    ####################################################################
    # cleanup channel folder to avoid overflow of storage
    before, after, deleted_files = cleanup_channel_folder( #pkg006
            folder=destination_dir,
            channel=ch_name,
            size_limit_mb=200
            )

    """ Defined global variables in '*_config_*.py' """
    global daq_tool # vendor executable, e.g. "mrdaq"
    
    global sensor_factor    # "sensor-factor": 1.001
    global resample_level   # "resample-level" for resample_pct(waveform, prpd, resample_level) in '*_pkg_*.py, and tf_pd_predict()
 
    global alternate_mode   #" alternate-mode":false, determine if use different gain alternatively
    global ch1_alt_gear     # if alternate_mode = False, initially ch1_alt_gear = 1, and next time 0, alternatively #20250120
    global ch2_alt_gear     # if alternate_mode = False, initially ch2_alt_gear = 1, and next time 0, alternatively #20250120
    global ch3_alt_gear     # if alternate_mode = False, initially ch3_alt_gear = 1, and next time 0, alternatively #20250120
    global ch4_alt_gear     # if alternate_mode = False, initially ch4_alt_gear = 1, and next time 0, alternatively #20250120
    global ch5_alt_gear     # if alternate_mode = False, initially ch5_alt_gear = 1, and next time 0, alternatively #20250120
    global ch6_alt_gear     # if alternate_mode = False, initially ch6_alt_gear = 1, and next time 0, alternatively #20250120
    global ch7_alt_gear     # if alternate_mode = False, initially ch7_alt_gear = 1, and next time 0, alternatively #20250120
    global ch8_alt_gear     # if alternate_mode = False, initially ch8_alt_gear = 1, and next time 0, alternatively #20250120
    # global ch9_alt_gear   # if alternate_mode = False, initially ch9_alt_gear = 1, and next time 0, alternatively #20250120 
    
    global pulse_len        ### "samples-per-waveform":256x4=1024 (ns), 256 samples per waveform
    global pulse_tlen       ### 50x4=200 (ns), pre-trigger time 200ns or 50 smples; not in settings.json
    global checking         ### "shc": 0: no SHC signal; 1: with SHC signal 
    
    global gear_1			# The gain of the 1st data collection
    global trigger_val_1  	# The trigger_val of the 1st data collection
    global sample_count_1	# The sample_count of the 1st data collection
    global sampling_time_1	# The sampling_time of the 1st data collection

    global gear_2
    global trigger_val_2
    global sample_count_2
    global sampling_time_2

    global gear_3
    global trigger_val_3
    global sample_count_3
    global sampling_time_3

    global gear_4
    global trigger_val_4
    global sample_count_4
    global sampling_time_4

    global LPF				# The LPF
    global HPF				# The HPF
    global HD_HPF           # The HD_HPF
    
    global daq_tool         # The name of OEM executable for control DAQ, e.g. "telescope_tool.1.1.7"
    global ss_name          # Substation name
    # global mqtt_pub_normal  # = f"{ss_name}/Normal"
    # global mqtt_pub_alarm   # = f"{ss_name}/Alarm"
    global mqtt_pub_topic
    
    global no_of_cluster	    ### 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301
    global cluster_threshold    #lhq_20260302: trigger_value_detect(prpd_path="prpd.csv",fitting_range=0.3,departing_delta=0.1,debug=True) --- fitting_range
    global calibration_factor   #lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction
    
    # Front-end AI for PD alarm through MQTT
    mqtt_pub( #pkg019
            message=f"{ss_name}({version}) ->"+ch_name,topic=mqtt_pub_topic) # Sending mqtt message to MQTT App.
    
    if check_settings_changed( #pkg007                         # check if settings.json of a channel is changed at Back-end (True)
            directory=destination_dir                   # destination_dir=f"/{home_user}/workspace64/{ch_name}"; destination_dir should be defined
        ):
        download_settings( #pkg008
                    directory=destination_dir)  # download settings.json of a channel to 'directory=destination_dir' 
    
    
    # Get 4 sets of settings for 4 times data collections for controlling DAQ by using CMD-Line
    (sensor_factor,         # (float) for adjusting the ratio of output/input of a PD sensor 
     resample_level,        # (global resample_level) for resample_for_prpd() and tf_pd_predict()
     alternate_mode,        # (bool) True: parameter setting alternatively, False: nom-alternatively
     pulse_len,             # (int) number of samples per pulse waveform
     pulse_tlen,            # (int) number of samples befrore triggering point
     checking,              # 1: issuing health checking signal, 0: not issuing health checking signal
     gear_1, trigger_val_1, sample_count_1, sampling_time_1,    # group 1: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_2, trigger_val_2, sample_count_2, sampling_time_2,    # group 1: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_3, trigger_val_3, sample_count_3, sampling_time_3,    # group 1: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_4, trigger_val_4, sample_count_4, sampling_time_4,    # group 1: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     LPF, HPF, HD_HPF,                                          # LPF: 0.1-69.9 MHz; HPF: 0.1-69.9 MHz; >=70, filter bypass
     no_of_cluster,												# 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301
     cluster_threshold,   #lhq_20260302: trigger_value_detect(prpd_path="prpd.csv",fitting_range=0.3,departing_delta=0.1,debug=True) --- fitting_range
     calibration_factor  #lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction
     ) = read_settings_json( #pkg009           # read 'settings.json' from directory
            directory=destination_dir   # destination_dir must be a defined dir_path
            ) 
     
    #### print(f"gear_1 = {gear_1}; gear_2 = {gear_2}; gear_3 = {gear_3}; gear_4 = {gear_4}")    # For debugging
    #### print(f"trigger_val_1 = {trigger_val_1}; trigger_val_2 = {trigger_val_2}; gtrigger_val_3 = {trigger_val_3}; trigger_val_4 = {trigger_val_4}")    # For debugging
  
    
    
    if alternate_mode:	# Now alternate_mode is used to indicate auto trigger_level detect
        run_cmd_single_line( #pkg010        # run OEM's cmdline or executable
            run_dir=f"/{home_user}/workspace64",  # dir_path of OEM executable: "/home/user/workspace64/"
            executable=daq_tool,	   	# the name of OEM's executable
            channel_no=channel_no, 		# channel_no=1,2,...,or 8						#lhq_20260216
            sample_count=1000,          # number of pulse waveform to be collected		#lhq_20260216
            sampling_time=10,           # time of DAQ duration (second)
            gear=1,                     # gear: 1 or 0 									#lhq_20260216
            trigger_val=0.02,            # (mV)											#lhq_20260216
            pulse_len=pulse_len,		# number of samples per pulse waveform
            pulse_tlen=pulse_tlen, 	    # number of samples before triggering point
            checking=0,			# 1: with SHC; 0: without SHC							#lhq_20260216
            d_lpf=LPF,			# LPF, 0.1-69.9 MHz; >=70, filter bypass				#lhq_20260216
            d_hpf=HPF,         	# HPF, 0.1-69.9 MHz; >=70, filter bypass				#lhq_20260216
            hd_hpf=HD_HPF		# 0: without hd_hpf; 1: with hd_hpf						#lhq_20260216
            )
            
        auto_trigger_val_1 = trigger_value_detect( #pkg011
            prpd_path=f"{source_dir}/{filename_prpd}",	# input prpd.csv (n,3) or (2,n)
            y_value=cluster_threshold,      # the x-value of blue curve at y equals y_value will be the trigger_value
            debug=False                      # True: show the graph
            )
            
        run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
            run_dir=f"/{home_user}/workspace64",  # dir_path of OEM executable: "/home/user/workspace64/"
            executable=daq_tool,	   	# the name of OEM's executable
            channel_no=channel_no, 		# channel_no=1,2,...,or 8						#lhq_20260216
            sample_count=1000,          # number of pulse waveform to be collected		#lhq_20260216
            sampling_time=10,           # time of DAQ duration (second)
            gear=0,                     # gear: 1 or 0 									#lhq_20260216
            trigger_val=0.2,            	# (mV)											#lhq_20260216
            pulse_len=pulse_len,		# number of samples per pulse waveform
            pulse_tlen=pulse_tlen, 	    # number of samples before triggering point
            checking=0,			# 1: with SHC; 0: without SHC							#lhq_20260216
            d_lpf=LPF,			# LPF, 0.1-69.9 MHz; >=70, filter bypass				#lhq_20260216
            d_hpf=HPF,         	# HPF, 0.1-69.9 MHz; >=70, filter bypass				#lhq_20260216
            hd_hpf=HD_HPF		# 0: without hd_hpf; 1: with hd_hpf						#lhq_20260216
            )
            
        auto_trigger_val_0 = trigger_value_detect( #pkg011
            prpd_path=f"{source_dir}/{filename_prpd}",	# input prpd.csv (n,3) or (2,n)
            y_value=cluster_threshold,      # the x-value of blue curve at y equals y_value will be the trigger_value
            debug=False                      # True: show the graph
            )
        
        trigger_val_1 = auto_trigger_val_0 if gear_1 == 0 else auto_trigger_val_1
        trigger_val_2 = auto_trigger_val_0 if gear_2 == 0 else auto_trigger_val_1
        trigger_val_3 = auto_trigger_val_0 if gear_3 == 0 else auto_trigger_val_1
        trigger_val_4 = auto_trigger_val_0 if gear_4 == 0 else auto_trigger_val_1
    
        #### print(f"{ch_name}: checking before 'run_cmdB' ====================== ", checking)
		
        t_daq = run_cmdB( #pkg012                   # run 4 times 'run_cmd_single_line()'; 't_daq' is the actual accumulated time of data acquisation
				run_dir=run_dir, 			        # dir for executable from OEM: "/home/user/workspace64/"
				executable=daq_tool,	    	    # The name of the OEM's excutable
				channel_no=channel_no,  			# the channel_number of current data collection
				# 1st data collection
				sample_count_1=sample_count_1, 		# number of pulses
				sampling_time_1=sampling_time_1,	# sampling duration
				gear_1=gear_1,                      # gear_1
				trigger_val_1=trigger_val_1,        # trigger_val_1
				# 2nd data collection            
				sample_count_2=sample_count_2,      # number of pulses
				sampling_time_2=sampling_time_2,    # sampling duration
				gear_2=gear_2,                      # gear_2
				trigger_val_2=trigger_val_2,        # trigger_val_2
				# 3rd data collection            
				sample_count_3=sample_count_3,      # number of pulses
				sampling_time_3=sampling_time_3,    # sampling duration
				gear_3=gear_3,                      # gear_3
				trigger_val_3=trigger_val_3,        # trigger_val_3
				# 4th data collection             
				sample_count_4=sample_count_4,      # number of pulses
				sampling_time_4=sampling_time_4,    # sampling duration
				gear_4=gear_4,                      # gear_4
				trigger_val_4=trigger_val_4,        # trigger_val_4
				# For all data collection
				pulse_len=pulse_len,			# number of samples per pulse waveform
				pulse_tlen=pulse_tlen,			# number of samples before triggering point
				checking=checking,				# SHC 1: with self-health-checking; 0: without self-health-checking
				d_lpf=LPF,					    # LPF 0.1-69.9 MHz; >=70, filter bypass
				d_hpf=HPF,                      # HPF, 0.1-69.9 MHz; >=70, filter bypass
				hd_hpf=HD_HPF                  # lna is used for hd_hpf in settings.json
				)				
    
    else:
        print(f"{ch_name}: checking before 'run_cmdB' ====================== ", checking)
		
        t_daq = run_cmdB( #pkg012          # run 4 times 'run_cmd_single_line()'; 't_daq' is the actual accumulated time of data acquisation
				run_dir=run_dir, 			        # dir for executable from OEM: "/home/user/workspace64/"
				executable=daq_tool,	    	    # The name of the OEM's excutable
				channel_no=channel_no,  			# the channel_number of current data collection
				# 1st data collection
				sample_count_1=sample_count_1, 		# number of pulses
				sampling_time_1=sampling_time_1,	# sampling duration
				gear_1=gear_1,                      # gear_1
				trigger_val_1=trigger_val_1,        # trigger_val_1
				# 2nd data collection            
				sample_count_2=sample_count_2,      # number of pulses
				sampling_time_2=sampling_time_2,    # sampling duration
				gear_2=gear_2,                      # gear_2
				trigger_val_2=trigger_val_2,        # trigger_val_2
				# 3rd data collection            
				sample_count_3=sample_count_3,      # number of pulses
				sampling_time_3=sampling_time_3,    # sampling duration
				gear_3=gear_3,                      # gear_3
				trigger_val_3=trigger_val_3,        # trigger_val_3
				# 4th data collection             
				sample_count_4=sample_count_4,      # number of pulses
				sampling_time_4=sampling_time_4,    # sampling duration
				gear_4=gear_4,                      # gear_4
				trigger_val_4=trigger_val_4,        # trigger_val_4
				# For all data collection
				pulse_len=pulse_len,			# number of samples per pulse waveform
				pulse_tlen=pulse_tlen,			# number of samples before triggering point
				checking=checking,				# SHC 1: with self-health-checking; 0: without self-health-checking
				d_lpf=LPF,					    # LPF 0.1-69.9 MHz; >=70, filter bypass
				d_hpf=HPF,                      # HPF, 0.1-69.9 MHz; >=70, filter bypass
				hd_hpf=HD_HPF                  # lna is used for hd_hpf in settings.json
				)	
    
    
    print ("lhq001 =====================================================================> t_daq = ", t_daq)
    
    time.sleep(1)
    
    # move file from '/data/' to channel data dir, e.g. 'ch1'
    move_file( #pkg013                                         # move *prpd.csv, *waveform.csv and *results.csv from "/home/user/workspace64/data/" to "home/user/workspace64/ch1/"
                source_dir,                             # 'source_dir' = '.../workspace64/data/';
                destination_dir,     		            # 'destination_dir' = '.../workspace64/ch1/' 
                filename_prpd=filename_prpd, 			# 'filename_prpd' = 'ch1_prpd.csv'
                filename_waveform=filename_waveform,	# 'filename_waveform' = 'ch1_waveform.csv'
                filename_result=filename_result         # 'filename_result' = 'ch1_result.csv'
                )		
    
    time.sleep(1)
    
    # Further process data and upload the processed to Back-end
    try:
        #
        data_upload( #pkg014
                    ch_name=ch_name,                # ch_name="ch1"
                    ai_dir=ai_dir,                  # ai_dir=f"/{home_user}/workspace64/pd_prediction_pkg"
                    trigger_val=trigger_val_1,      # trigger_val is displayed as the trigger level at Back-end
                    upload_type=upload_type,        # upload_type="-uploaddata"
                    pulse_len=pulse_len,            # number of samples per pulse/waveform
                    t_daq=t_daq                     #lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
                    )        
    except Exception as e:
        print("Exceptions occured in: data_upload()")
        traceback.print_exc()
    
    print("data just moved.   time.sleep(1)")
    time.sleep(1)

def read_result(                #lhq_20251009 read "delt_t" or other item from "result.json"
        result_path="result.json", 
        item="delta_t"
        ):
    #import json
    print ("lhq002 =====================================================================> result_path = ", result_path)
    #time.sleep(1)
    try:
        with open(result_path, 'r') as f:
            data = json.load(f)
        value = data.get(item)
        return float(value) if value is not None else None
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        print(f"Error reading {result_path}: {e} E11_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E11")
        return None


def check_channel_info( #pkg004
        ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", 
        dir=bin_dir): 
    # Construct the path to the JSON file: "/home/usr/workspace64/"
    file_path = os.path.join(dir, "channelsinfo.json")
    
    # Check if the file exists
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found. E04______________________________________________________________________________________E04")
        return False
    
    # Load the JSON data from channelsinfo.json
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    # Check if 'ch' is in the 'panels' list; 
    if ch in data.get('panels', []):
        return True
    else:
        return False


def check_channelsinfo_changed( #kpg029
                        directory=bin_dir): # bin_dir=f"/{home_user}/workspace64"
    try:
        # Run the command and capture its output
        output = subprocess.check_output([f"/{home_user}/workspace64/gobloblinux64", "-channelsinfochanged"], stderr=subprocess.STDOUT, text=True, cwd=directory)

        # Process the output
        if output.strip() == "true":
            return True
        elif output.strip() == "false":
            return False
        else:
            print("E05______________________________________________________________________________________E05")
            print("Unexpected output 'fun -> check_channelsinfo_changed()':", output)
            return None
    except subprocess.CalledProcessError as e:
        print("E07______________________________________________________________________________________E07")
        print("Error executing command 'fun -> check_channelsinfo_changed()':", e.output)
        return None


""" Check if the Back-end settings.json has been changed. Calling './gobloblinux64' with '-settingschanged' in 'destination_dir'. """
""" To be called in ch_process() """
# rev_20250923
def check_settings_changed( #pkg007    # check if settings.json of a channel is changed at Back-end (True)
        directory=ch1_dir       # ch1_dir=f"/{home_user}/workspace64/ch1"; ch1_dir should be a defined
    ): 
    try:
        # Run the command and capture its output
        output = subprocess.check_output([f"/{home_user}/workspace64/gobloblinux64", "-settingschanged"], stderr=subprocess.STDOUT, text=True, cwd=directory)
        # Process the output
        if output.strip() == "true":
            return True
        elif output.strip() == "false":
            return False
        else:
            print("Unexpected output:", output)
            return None
    except subprocess.CalledProcessError as e:
        print("Error executing command:", e.output)
        return None

""" Changing file name to prpd.csv and waveform.csv for uploading, uploading and add prifix of date-time to uploaded and keeping them in Ch folder """
""" To be called in 'ch_process()' """
# """ 20240901 """
def data_upload( #pkg014
                ch_name="ch1",                                  # ch_name="ch1"
                ai_dir=f"/{home_user}/workspace64/pd_prediction_pkg", # ai_dir=f"/{home_user}/workspace64/pd_prediction_pkg"
                trigger_val=2,                                  # trigger_val is displayed as the trigger level at Back-end
                upload_type="-uploaddata",                      # upload_type="-uploaddata"
                pulse_len=256,                                  # number of samples per pulse/waveform
                t_daq=40.0                                      #lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
    ):
    
    global sensor_factor    # "sensor-factor", to normal the reading value
    global resample_level   # x% for resampling of row waveform to correct prpd.cav
    global home_user        # "home/mr"
    
    try:
        ch_dir = f"/{home_user}/workspace64/{ch_name}" # current channel dir
        # print("data_dir = ", data_dir)
			
        # Filenames based on channel
        filename_prpd = f"{ch_name}_prpd.csv"			# filename of 'ch*_prpd.csv' in ch_dir
        filename_waveform = f"{ch_name}_waveform.csv"	# filename of 'ch*_waveform.csv' in ch_dir
        filename_result = f"{ch_name}_result.json"		# filename of 'ch*_result.json' in ch_dir
        
        # Rename filename_prpd in ch_dir into 'prpd.csv'; 
        os.rename(os.path.join(ch_dir, filename_prpd), os.path.join(ch_dir, "prpd.csv"))    # prpd[] (n,3)
        # Rename filename_waveform in ch_dir into 'waveform.csv'; 
        os.rename(os.path.join(ch_dir, filename_waveform), os.path.join(ch_dir, "waveform.csv"))
        # Rename filename_result in ch_dir into 'result.json'; 
        os.rename(os.path.join(ch_dir, filename_result), os.path.join(ch_dir, "result.json"))
        
        # fimename variables
        prpd_fn = "prpd.csv"
        waveform_fn ="waveform.csv"
        meta_fn = "meta.json"
        settings_fn = "settings.json"
        
        # form meta_file_path
        meta_file_path = os.path.join(ch_dir, meta_fn)
        
        # form prpd_file_path and load prpd.csv
        prpd_file_path = os.path.join(ch_dir, prpd_fn)
        prpd_data1214 = read_prpd_file( #pkg017               # prpd_data1214[] (n,3)
                            file_path=prpd_file_path
                            )	
        # print (f"prpd_data1214: shape = ({prpd_data1214.shape}) {'0' * 200}")
        
        # form waveform_file_path and load waveform.csv
        waveform_file_path = os.path.join(ch_dir, waveform_fn)
        waveform_data = read_waveform_file( #pkg020           # waveform_data[] (n,m)
                            file_path=waveform_file_path, 
                            pulse_len=pulse_len
                            ) 
        
        # resample_for_prpd() to get corrected prpd_data
        if no_of_cluster == 1:      # no_of_cluster is used to decide resample function. 0: resample_for_prpd(); 1: resample_for_prpd_envelope()
            prpd_data = resample_for_prpd_envelope( #pkg021 # (n,3)
                                    waveform_data, 
                                    prpd_data1214, 
                                    threshold_fraction=calibration_factor
                                    )
        else:
            prpd_data = resample_for_prpd( #pkg022  # (n,3)
                                    waveform_data,
                                    prpd_data1214,
                                    percent_trigger_level=resample_level   # percentage used to determine trigger level in resampling
                                    ) 
        # print(f"prpd_data: shape = ({prpd_data.shape}) {'1' * 200}")
        
        prpd_data_T = prpd_data.T[:2] 			# Convert prpd[n:3] to prpd[2:n]
        num_columns = prpd_data_T.shape[1]		# 'num_columns' is the number of columns of 'prpd_data_T' or the number of rows of 'prpd_data'
        prpd_data_T[0] /= 1000					# Convert 'mV' into 'V'
        # print(f"prpd_data_T: shape = ({prpd_data_T.shape}) {'1' * 200}")
        waveform_data /= 1000					# Convert 'mV' into 'V'
        
        num_samples = waveform_data.shape[1]	# 'num_samples' is the samples per waveform
        
        waveform_data *= sensor_factor  # 20241230; multiply whole array by sensor_factor
        prpd_data_T[0] *= sensor_factor # Multiply the 1st row by sensor_factor
        
        # ~ csv_txt_array_write( #pkg016
                        # ~ file_path=prpd_file_path, 
                        # ~ a=prpd_data_T, 
                        # ~ transpose=False, 
                        # ~ df="{:.7f}", 
                        # ~ delimiter="\t"
                        # ~ )        
                
        # ~ csv_txt_array_write( #pkg016
                        # ~ file_path=waveform_file_path, 
                        # ~ a=waveform_data, 
                        # ~ transpose=False, 
                        # ~ df="{:.7f}", 
                        # ~ delimiter="\t"
                        # ~ )  
    
        # Form destination path for files
        sensor_ai_cluster_json_path = os.path.join(ch_dir, "sensor-ai-cluster.json")
        prpd_overall_csv_path = os.path.join(ch_dir, "prpd.csv")
        waveform_overall_csv_path = os.path.join(ch_dir, "waveform.csv")
        settings_file_path =  os.path.join(ch_dir, "settings.json")   # For extending to "sensor-ai-cluster.json"
        
        cluster_num=0               # 0=Auto; for PyTorch model (JJS)
        min_cluster_size=5          # for PyTorch model (JJS)
        predict_from_prpd=True      # for PyTorch model (JJS)
        predict_from_pulse=False    # for PyTorch model (JJS)
        
        
        current_dir=os.getcwd()     # for storage of 'current_dir' !!!!!!!!!!
        os.chdir(ai_dir)            # change pwd to 'ai_dir' !!!!!!!!!!!!!!!!
        
        #jjs_str = pd_predict(waveform_file_path, prpd_file_path, cluster_num, min_cluster_size, predict_from_prpd, predict_from_pulse)    #lhq_20250802

        # ~ tf_prpd_data,_,_,_,_ = csv_txt_array_read( #pkg023
                                # ~ file_path=prpd_file_path, 
                                # ~ transpose=True, 
                                # ~ left_n=0)
        
        # ~ tf_waveform_data,_,_,_,_ = csv_txt_array_read( #pkg023
                                # ~ file_path=waveform_file_path, 
                                # ~ transpose=False, 
                                # ~ left_n=0)
        
        # ~ print("tf_waveform_data.shape = ", tf_waveform_data.shape, ", tf_waveform_data =", tf_waveform_data)
        file_basepath=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ2"   # file_basepath is only used when prpd dataset need to be stored; when debugging=True 
        
        # 'jjs_str' is used because previously PyTorch model created by JJS is used for Front-end AI or Sensor AI
        try:
            #
            jjs_str = tf_pd_predict( #ai000                         # This function is for PD prediction and 'return predict_string+"; "+version'
                                    prpd_data_T.T,                  # prpd_data_T (2,n), prpd_data_T,T (n,2)
                                    waveform_data,                  # [waveform_data:np.array,]: input waveform[]
                                    class_labels,                   # [class_labels,]: class_labels=['Internal', 'Noise', 'Shc'] 
                                    file_basepath,                  # [file_basepath,]: file_basepath should be basepath without '.csv' to form file_path: for saving splitted prpd_rs and waveform_data; f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER"
                                    n_of_c=0,                       # [n_of_c=4,]: # Number of clusters. If 0, determine optimal number via silhouette analysis: int
                                    n_max=8,                        # [n_max=8,]: # Maximum clusters to consider when determining optimal cluster count: int
                                    trigger_pct = resample_level,   # [trigger_pct = 60.0,]: percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
                                    time_features=True,             # [time_features=True,]: Whether to include time-domain features in hybrid_waveform_clustering(): bool
                                    freq_weight=0.6,                # [freq_weight=0.5,]: Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
                                    debugging=False,                # [debugging=True]: If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed; 
                                    t_daq=t_daq                     # lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
                                    )                               # file_basepath=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"
        except Exception as e:
            print("Exception occurred in: jjs_str = tf_pd_predict() #ai000")
            traceback.print_exc()      # shows the exact file + line inside tf_pd_predict's package
            raise                      # keep this so data_upload()'s own handler still sees the failure
        
                                    
        print(f"The TF predict string = {jjs_str}")
        
        now = datetime.now().strftime("%Y%m%d_%H%M%S")    # LHQ_20260615
        
        pd_alarm_msg = f"PDA-{now}-{ss_name}-{ch_name}: {jjs_str}"
        mqtt_pub( #pkg019
                message=pd_alarm_msg,
                topic=mqtt_pub_topic)
        
        # LHQ_20260615 Add jjs_str to first line of sensor-ai-cluster.json 
        #########json_add_str(json_file_path='sensor-ai-cluster.json', str_add=pd_alarm_msg)
        json_add_str_and_extend( #pkg024
                            json_file_path='sensor-ai-cluster.json', 
                            str_add=pd_alarm_msg, 
                            json_file_to_be_extended_path=settings_file_path) # settings_path =  os.path.join(data_dir, "settings.json")   # LHQ_20260615
        
        # shutil.move('m4_output.json', sensor_ai_json_path)            #
        
        
        shutil.move('sensor-ai-cluster.json', sensor_ai_cluster_json_path)      # sensor_ai_json_path = os.path.join(data_dir, "sensor-ai-cluster.json"); data_dir = f"/{home_user}/workspace64/{ch_name}"
        shutil.move('prpd_overall.csv', prpd_overall_csv_path)
        shutil.move('waveform_overall.csv', waveform_overall_csv_path)
        
        # shutil.move('prpd_resampled.txt', prpd_file_path)             # 
        #shutil.move('prpd_resampled.csv', prpd_file_path)               # prpd_file_path = os.path.join(data_dir, prpd_fn)
        print(f"The result from Sensor-AI: {jjs_str} ")
        print("E0003")
        
        # if bandwidth_saving is true, reduce the waveform
        if bandwidth_saving_true( #pkg025    # bandwidth_saving is downloaded in settings.json and synchronanized to meta.json 
                            meta_file_path=meta_file_path   #lhq_20260115 to [[meta_file_path=settings_file_path]] 
                            ):
            print("E0006")
            no_of_new_rows = reduced_waveform( #pkg026   # reduce number of waveforms; only keep the representative waveform of each cluster; the reduction is according to "sensor-ai-cluster.json"
                                    waveform_file_path=waveform_file_path,  # waveform_file_path = os.path.join(data_dir, waveform_fn); 'home/user/workspace64/ch1/waveform.csv'
                                    sensor_ai_cluster_json_path=sensor_ai_cluster_json_path # sensor_ai_json_path = os.path.join(data_dir, "sensor-ai-cluster.json"); 'home/user/workspace64/ch1/sensor-ai-cluster.json'
                                    )
        else:
            no_of_new_rows = num_columns    
        
        # ~ print("no_of_new_rows = ", no_of_new_rows)    
        # ~ print("E0004")
        os.chdir(current_dir)  # return from 'ai_dir' to previously stored 'current_dir'
               
        # Update trigger_level to 'meta.json'    
        meta_path = os.path.join(ch_dir, "meta.json")	# 
        with open(meta_path, 'r+') as file:
            meta_data = json.load(file)
            meta_data['samples-per-waveform'] = num_samples				# 'num_samples = waveform_data.shape[1]': number of samples per waveform
            meta_data['daq-triggering-threshold'] = trigger_val/1000	# Convert 'trigger_val' from 'mV' to 'V'
            meta_data['no-of-waveforms-collected'] = no_of_new_rows # num_columns		# 'num_columns = prpd_data_T.shape[1]': the number of waveforms collected
            file.seek(0)
            json.dump(meta_data, file, indent=4)
            file.truncate()        
        
        # Execute a CMD-Line in 'data_dir' to upload 'prpd.csv', 'waveform.csv', 'meta.json' etc to Back-end
        #result = subprocess.run([f"/{home_user}/workspace64/gobloblinux64", upload_type], cwd=data_dir)
        result = subprocess.run([f"/{home_user}/workspace64/gobloblinux64", upload_type], cwd=ch_dir)
        
        if result.returncode != 0:
            return result.returncode  # Return the error code if subprocess fails
        
        new_prpd = f"{now}_{ch_name}_prpd.csv"
        new_waveform = f"{now}_{ch_name}_waveform.csv"
        new_result = f"{now}_{ch_name}_result.json"
        
        os.rename(os.path.join(ch_dir, "prpd.csv"), os.path.join(ch_dir, new_prpd))			# '.../bin/ch1/prpd.csv' -> '.../bin/ch1/DT-stamp_ch1_prpd.csv'
        os.rename(os.path.join(ch_dir, "waveform.csv"), os.path.join(ch_dir, new_waveform))	# '.../bin/ch1/waveform.csv' -> '.../bin/ch1/DT-stamp_ch1_waveform.csv'
        os.rename(os.path.join(ch_dir, "result.json"), os.path.join(ch_dir, new_result))	# '.../bin/ch1/result.json' -> '.../bin/ch1/DT-stamp_ch1_result.json'
        
        waveform_filepath= os.path.join(ch_dir, new_waveform)                 # "/home/pi5/workspace64/ch1/ch1_waveform.csv"
        prpd_filepath= os.path.join(ch_dir, new_prpd)                         # "/home/pi5/workspace64/ch1/ch1_prpd.csv"
  
        return waveform_filepath, prpd_filepath #0  # Return 0 on success

    except Exception as e:
        print("Exceptions occured in: data_upload() E02______________________________________________________________________________________E02")
        print(f"Error in 'data_upload()': {e} E12_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E12")
        print("Exceptions occured in: data_upload() E02______________________________________________________________________________________E02")
        return 1  # Return non-zero on failure

""" Delete data file created num_of_days ago """
""" To be called in 'main()' of mr_main_v03 """
""" 20240902 """
def delete_days_ago( #pkg001
                    file_dir, 
                    filename_pattern_1="*prpd.csv", 
                    filename_pattern_2="*waveform.csv", 
                    filename_pattern_3="*result.json",
                    filename_pattern_4="settings.json_*",
                    filename_pattern_5="*.zip",
                    num_of_days=30):
    # Calculate the cutoff date
    cutoff_date = datetime.now() - timedelta(days=num_of_days)

    # List for storing all patterns
    patterns = [filename_pattern_1, filename_pattern_2, filename_pattern_3, filename_pattern_4, filename_pattern_5]

    # Process each pattern
    for pattern in patterns:
        # Build the full path pattern
        full_path_pattern = os.path.join(file_dir, pattern)

        # List all files matching the pattern
        files = glob.glob(full_path_pattern)

        # Check if files are found; if not, continue to next pattern
        if not files:
            continue

        # Iterate over the list of files
        for file in files:
            # Get the modification time of the file
            file_mod_time = datetime.fromtimestamp(os.path.getmtime(file))

            # Compare the file modification time with the cutoff date
            if file_mod_time < cutoff_date:
                # Delete the file if it's older than the cutoff date
                os.remove(file)
                print(f"Deleted: {file}")

""" Deleate files with a certain pattern """
""" To be called in 'main()' of mr_main_v03 """
""" 20240902 """
def delete_file_with_pattern( #pkg027
                        file_dir=".", 
                        name_pattern="ch1*.csv"):
    # Create the full path pattern by combining the directory and the name pattern
    path_pattern = os.path.join(file_dir, name_pattern)
    
    # Use glob to find all files matching the pattern
    files_to_delete = glob.glob(path_pattern)
    
    # If no files are found, return False to indicate nothing was deleted
    if not files_to_delete:
        print("No files found to delete.")
        return False

    # Initialize a flag to track success
    all_deleted_successfully = True
    
    # Loop through the list of file paths and remove each file
    for file_path in files_to_delete:
        try:
            os.remove(file_path)
            print(f"Deleted file: {file_path}")
        except Exception as e:
            print(f"Error in 'delete_file_with_pattern()': {e} E13_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E13")
            all_deleted_successfully = False

    # Return True if all files were successfully deleted, otherwise False
    return all_deleted_successfully

""" Download channelsinfo.json of the directory; the file is stored in f'/{home_user}/workspace64/bin' """
""" To be called in 'update_channelsinfo()' """
""" 20240901 """
def download_channelsinfo( #pkg028
                    directory=bin_dir): # bin_dir=f"/{home_user}/workspace64"):
    try:
        # Run the command and capture its output
        output = subprocess.check_output([f"/{home_user}/workspace64/gobloblinux64", "-downloadchannelsinfo"], stderr=subprocess.STDOUT, text=True, cwd=directory)

        # Process the output
        print("output of the command 'subprocess.check_output()' ====== ", output.strip())  # Print the output of the command
    except subprocess.CalledProcessError as e:
        print("Error executing command:", e.output)

""" Download 'settings.json' of the channel. Calling './gobloblinux64' with '-downloadsettings' in 'destination_dir'. """
""" To be called in ch_process() """
""" 20240831 """
def download_settings( #pkg008
        directory=ch1_dir): # ch1_dir=f"/home/{home_user}/workspace64/ch1"):
    try:
        # Run the command and capture its output
        output = subprocess.check_output([f"/{home_user}/workspace64/gobloblinux64", "-downloadsettings"], stderr=subprocess.STDOUT, text=True, cwd=directory)

        # Process the output
        print("output of the command 'subprocess.check_output()' ====== ", output.strip())  # Print the output of the command
        
        # LHQ_20250523
        settings_path=directory+"/settings.json"
        meta_path=directory+"/meta.json"
        sync_bandwidth_saving( #pkg033
                        settings_path=settings_path, meta_path=meta_path)
        
    except subprocess.CalledProcessError as e:
        print("Error executing command:", e.output)


def internet_connected( #pkg002
            timeout: float = 2.0
            ) -> bool:
    """
    Attempt to open a TCP connection to 8.8.8.8 on port 53 (DNS).
    Returns True if successful, False otherwise.
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(("8.8.8.8", 53))
        sock.close()
        return True
    except socket.timeout:
        return False
    except OSError as e:
        # errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ECONNREFUSED, etc.
        return False

import logging
logging.basicConfig( #pkg029
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[logging.StreamHandler()]   # only journald
)

def log_cm( #pkg018
        log_msg):
    logging.info(log_msg) 


def move_file( #pkg013                                     # move *prpd.csv, *waveform.csv and *results.csv from "/home/user/workspace64/data/" to "home/user/workspace64/ch1/"
            source_dir,                             # 'source_dir' = '.../workspace64/data/';
            destination_dir,                        # 'destination_dir' = '.../workspace64/ch1/'                       
            filename_prpd="ch1_prpd.csv",           # 'filename_prpd' = 'ch1_prpd.csv'          
            filename_waveform="ch1_waveform.csv",   # 'filename_waveform' = 'ch1_waveform.csv'  
            filename_result="ch1_result.json"       # 'filename_result' = 'ch1_result.csv'    
            ):
    # List of filenames to be moved
    files_to_move = [filename_prpd, filename_waveform, filename_result]

    # Ensure destination directory exists, create if it doesn't
    os.makedirs(destination_dir, exist_ok=True)

    # Move each file from the source directory to the destination directory
    for filename in files_to_move:
        src_path = os.path.join(source_dir, filename)
        dst_path = os.path.join(destination_dir, filename)
        
        try:
            # Move file
            shutil.move(src_path, dst_path)
            print(f"Moved {filename} to {destination_dir}")

            # Set permissions (mode) of the moved file
            print("before os.chmod(dst_path, 0o666)")
            os.chmod(dst_path, 0o666)  # Example: Set mode to 666 (rw-rw-rw-)
            print("after os.chmod(dst_path, 0o666)")
            # Alternatively, you can use 0o777 for full permissions (rwxrwxrwx), 
            # but be cautious about security implications of giving such broad permissions.
        except Exception as e:
            print(f"Error in 'move_file()': {e} E14_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E14")
            print("Exceptios occured in: move_file()")
            print("Catch attention: E06______________________________________________________________________________________E06")


def mqtt_pub( #pkg019
            message="s1p1", host='20.188.124.61', port='1883', topic=mqtt_pub_topic, username='user', password='1234', QoS='2'):
    
    #Publish an IP address to an MQTT topic using mosquitto_pub command.
    
    #:param ip_address: IP address to publish
    #:param host: MQTT broker host, default is 'localhost'
    #:param port: MQTT broker port, default is '1883'
    #:param topic: MQTT topic to publish to, default is 'python/mqtt/msgs'
    #:param username: MQTT broker username, default is 'userlhq2'
    #:param password: MQTT broker password, default is 'userlhq2'
    #global mqtt_pub_topic
    #topic = topic
    #message = message
    
    command = [
        'mosquitto_pub',
        '-h', host,
        '-p', port,
        '-t', topic,
        '-u', username,
        '-P', password,
        '-m', message,
        '-q', QoS
    ]
    subprocess.run(command)

#########################################################################
# START read_ routines ##################################################
    
# ~ def read_prpd_waveform_fileB(   # read *prpd.csv and *waveform.csv at one time
                # ~ run_dir,        # "/home/user/workspace64/
                # ~ channel_no=1,   # channel_no=1
                # ~ pulse_len=256   # number of samples per pulse/waveform
                # ~ ):
    # ~ #lhq_20250804
    # ~ try:
        # ~ prpd_path = f"{run_dir}/data/ch{channel_no}_prpd.csv"
        # ~ waveform_path = f"{run_dir}/data/ch{channel_no}_waveform.csv"

        # ~ prpd = read_prpd_fileB(file_path=prpd_path) # (n, 3)
        # ~ waveform = read_waveform_fileB(file_path=waveform_path, pulse_len=pulse_len) # (n, m)

        # ~ if prpd.shape[0] != waveform.shape[0] or prpd.shape[0] < 2 or waveform.shape[0] < 2:
            # ~ print(f"Mismatch: prpd.shape[0] = {prpd.shape[0]}, waveform.shape[0] = {waveform.shape[0]}")
            # ~ raise ValueError("Mismatch in data dimensions")

        # ~ return prpd, waveform

    # ~ except Exception as e:
        # ~ print(f"Error in 'read_data_fileB()': {e} E13______________________________________________________________________________________E13")
        # ~ print("Using fallback data for PRPD and waveform.")

        # ~ prpd_e = np.zeros((2, 3))
        # ~ prpd_e[:, 0] = 0.5
        # ~ prpd_e[:, 1] = 90.0
        # ~ prpd_e[:, 2] = 10

        # ~ waveform_e = np.zeros((2, int(pulse_len)))
        # ~ if int(pulse_len) > 9:
           # ~ waveform_e[:, 9] = 0.5

        # ~ return prpd_e, waveform_e


# ~ def read_prpd_fileB(file_path=f"/home/user/workspace64/data/ch1_prpd.csv"):
    # ~ #lhq_20250804
    # ~ try:
        # ~ with open(file_path, 'r') as file:
            # ~ line = file.readline()
            # ~ if ',' in line:
                # ~ delimiter = ','
            # ~ elif '\t' in line:
                # ~ delimiter = '\t'
            # ~ else:
                # ~ delimiter = None  # Let numpy auto-detect whitespace

        # ~ data = np.loadtxt(file_path, delimiter=delimiter) # (n, 3)

        # ~ if data.ndim == 1:
            # ~ data = data.reshape(1, -1)

        # ~ if data.shape[1] != 3:
            # ~ print(f"Warning: PRPD data shape is {data.shape}, expected 3 columns.")

        # ~ print("Filename =", file_path)
        # ~ return data

    # ~ except Exception as e:
        # ~ print(f"Error in 'read_prpd_fileB()': {e}")
        # ~ print("Fall back 'prpd_e.csv' is used. E12______________________________________________________________________________________E12")

        # ~ prpd_e = np.zeros((2, 3))
        # ~ prpd_e[:, 0] = 0.5    # amplitude
        # ~ prpd_e[:, 1] = 90.0  # phase angle
        # ~ prpd_e[:, 2] = 10     # count
        # ~ return prpd_e

# ~ def read_waveform_fileB(                # Read '.../bin/ch1/waveform.csv' 20241214
                # ~ file_path=f"/home/user/workspace64/data/ch1_waveform.csv", 
                # ~ pulse_len=256           # number of samples per pulse/waveform
                # ~ ):
    # ~ #lhq_20250804
    # ~ try:
        # ~ # Detect delimiter
        # ~ with open(file_path, 'r') as file:
            # ~ first_line = file.readline()
            # ~ if ',' in first_line:
                # ~ delimiter = ','
            # ~ elif '\t' in first_line:
                # ~ delimiter = '\t'
            # ~ else:
                # ~ delimiter = None  # Let numpy auto-handle whitespace

        # ~ # Load data
        # ~ data = np.loadtxt(file_path, delimiter=delimiter) # (n, m)

        # ~ # Ensure it's 2D
        # ~ if data.ndim == 1:
            # ~ data = data.reshape(1, -1)

        # ~ # Optional shape check
        # ~ if data.shape[1] != pulse_len:
            # ~ print(f"Warning: Loaded waveform shape is {data.shape}, expected pulse_len={pulse_len}")

        # ~ return data

    # ~ except Exception as e:
        # ~ print(f"Error in 'read_waveform_fileB()': {e}")
        # ~ print("Fallback waveform_e is used. E09______________________________________________________________________________________E09")

        # ~ # Always fallback to (2, pulse_len)
        # ~ waveform_e = np.zeros((2, int(pulse_len)))
        # ~ if pulse_len > 9:
            # ~ waveform_e[:, 9] = 0.5  # set spike at 10th sample (index 9)

        # ~ return waveform_e
########################################################################
# START read_ routines #################################################
# New read_prpd_waveform_file() ########################################
def read_prpd_waveform_file( #pkg015    # read *prpd.csv and *waveform.csv at one time
                run_dir,                # "/home/user/workspace64/
                channel_no=1,           # channel_no=1
                pulse_len=256           # number of samples per pulse/waveform
                ):
    #lhq_20250804
    try:
        prpd_path = f"{run_dir}/data/ch{channel_no}_prpd.csv"
        waveform_path = f"{run_dir}/data/ch{channel_no}_waveform.csv"

        prpd = read_prpd_file( #pkg017
                        file_path=prpd_path
                        ) # (n, 3)
                        
                        
        waveform = read_waveform_file( #pkg020
                        file_path=waveform_path, 
                        pulse_len=pulse_len) # (n, m)

        if prpd.shape[0] != waveform.shape[0] or prpd.shape[0] < 2 or waveform.shape[0] < 2:
            print(f"Mismatch: prpd.shape[0] = {prpd.shape[0]}, waveform.shape[0] = {waveform.shape[0]}")
            raise ValueError("Mismatch in data dimensions")

        return prpd, waveform

    except Exception as e:
        print(f"Error in 'read_prpd_waveform_fileB()': {e} E01_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E01")
        print("Using fallback data for PRPD and waveform.")

        prpd_e = np.zeros((2, 3))
        prpd_e[:, 0] = 0.5
        prpd_e[:, 1] = 90.0
        prpd_e[:, 2] = 10

        waveform_e = np.zeros((2, int(pulse_len)))
        if int(pulse_len) > 9:
            waveform_e[:, 9] = 0.5

        return prpd_e, waveform_e

# New read_prpd_file() ##################################################
def read_prpd_file( #pkg017
        file_path=f"/home/user/workspace64/data/ch1_prpd.csv"):
    #lhq_20260430
    try:
        a,nr,nc,nr0,nc0 = csv_txt_array_read( #pkg023
                                        file_path=file_path, 
                                        transpose=False, 
                                        left_n=0)
        print(f"Read OK — original shape=({nr0},{nc0}), returned shape=({nr},{nc})")
        return a
    except IOError as e:
        # File missing, unreadable, or empty
        print(f"File error: {e} E02_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E02")

    except ValueError as e:
        # Bad data structure or left_n out of range
        print(f"Data error: {e} E03_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E03")
   

def read_waveform_file( #pkg020         # Read '.../bin/ch1/waveform.csv' 20241214
                file_path=f"/home/user/workspace64/data/ch1_waveform.csv", 
                pulse_len=256           # number of samples per pulse/waveform
                ):
    #lhq_20260430
    try:
        a,nr,nc,nr0,nc0 = csv_txt_array_read( #pkg023
                                        file_path=file_path, 
                                        transpose=False, 
                                        left_n=0)
        print(f"Read OK — original shape=({nr0},{nc0}), returned shape=({nr},{nc})")
        return a
    except IOError as e:
        # File missing, unreadable, or empty
        print(f"File error: {e} E04_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E04")

    except ValueError as e:
        # Bad data structure or left_n out of range
        print(f"Data error: {e} E05_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E05")


def read_settings_json( #pkg009    # read 'settings.json' from directory
        directory=ch8_dir   # ch8_dir must be a defined dir_path
        ): 
    global pulse_tlen0
    # Construct the full path to the JSON file
    file_path = os.path.join(directory, 'settings.json')
    
    # Read the JSON file
    with open(file_path, 'r') as file:
        settings = json.load(file)
    
    # Extract the values and assign them to variables
    sensor_factor = settings.get("sensor-factor")           #"sensor-factor":-2
    resample_level = settings.get("resample-level")         #"resample-level":20 # Resample level for resample_pct(waveform, prpd, x) in mr_pkg_v05.py
    alternate_mode = settings.get("alternate-mode")         #True: use gear=ch1_alt_gear=1 or 0 alternatively #20250120
    no_of_cluster = settings.get("no-of-cluster")			# 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301
    cluster_threshold = settings.get("cluster-threshold")   #lhq_20260302: trigger_value_detect(prpd_path="prpd.csv",fitting_range=0.3,departing_delta=0.1,debug=True) --- fitting_range
    calibration_factor = settings.get("calibration-factor")  #lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction
    
    pulse_len = settings.get("samples-per-waveform")        ### 20250320 "samples-per-waveform":256x4=1024 (ns), 256 samples per waveform
    pulse_tlen = settings.get("prpd-col") #pulse_tlen0      #?_20250703 "prpd-col" of sensor setting at Back-end is used to pass "pulse_tlen"
    shc_value = settings.get("shc")                         ### "shc":false     # 0: no SHC signal; 1: with SHC signal 
    checking = 1 if shc_value is True else 0 if shc_value is False else None ### "shc":false     # 0: no SHC signal; 1: with SHC signal 


    gear_1 = settings.get("gear_1")
    trigger_val_1 = settings.get("trigger_val_1")
    sample_count_1 = settings.get("sample_count_1")
    sampling_time_1 = settings.get("sampling_time_1")
    
    gear_2 = settings.get("gear_2")
    trigger_val_2 = settings.get("trigger_val_2")
    sample_count_2 = settings.get("sample_count_2")
    sampling_time_2 = settings.get("sampling_time_2")
    
    gear_3 = settings.get("gear_3")
    trigger_val_3 = settings.get("trigger_val_3")
    sample_count_3 = settings.get("sample_count_3")
    sampling_time_3 = settings.get("sampling_time_3")
    
    gear_4 = settings.get("gear_4")
    trigger_val_4 = settings.get("trigger_val_4")
    sample_count_4 = settings.get("sample_count_4")
    sampling_time_4 = settings.get("sampling_time_4")
    
    LPF = settings.get("LPF")
    HPF = settings.get("HPF")
    lna_value = settings.get("lna")
    HD_HPF = 1 if lna_value is True else 0 if lna_value is False else None
    
    print(f"checking = {checking}; Catch attention: E10______________________________________________________________________________________E10")
    
    return (
     sensor_factor,         # (float) for adjusting the ratio of output/input of a PD sensor 
     resample_level,        # (float)% being read into (global resample_level) and used in resample_for_prpd()
     alternate_mode,        # (bool) True: parameter setting alternatively, False: nom-alternatively
     pulse_len,             # (int) number of samples per pulse waveform
     pulse_tlen,            # (int) number of samples befrore triggering point
     checking,              # 1: issuing health checking signal, 0: not issuing health checking signal
     gear_1, trigger_val_1, sample_count_1, sampling_time_1,    # group 1: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_2, trigger_val_2, sample_count_2, sampling_time_2,    # group 2: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_3, trigger_val_3, sample_count_3, sampling_time_3,    # group 3: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     gear_4, trigger_val_4, sample_count_4, sampling_time_4,    # group 4: gear=1/0; trigger_val (mV); number of pulses of this DAQ; sampling duration 
     LPF, HPF, HD_HPF,                                          # LPF: 0.1-69.9 MHz; HPF: 0.1-69.9 MHz; >=70, filter bypass
     no_of_cluster,												# 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301
     cluster_threshold,   #lhq_20260302: trigger_value_detect(prpd_path="prpd.csv",fitting_range=0.3,departing_delta=0.1,debug=True) --- fitting_range
     calibration_factor  #lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction
     )

def read_channelsinfo_json( #pkg030
                    key="upload-interval", 
                    dir=bin_dir, fn="channelsinfo.json"):
    file_path = os.path.join(dir, fn)		# '.../bin/channelsinfo.json'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    if key not in data:
        raise KeyError(f"The key '{key}' is not found in the JSON file.")
    
    value = data[key]
    
    if not isinstance(value, int):
        raise ValueError(f"The value of the key '{key}' is not an integer.")
    
    return value

def resample_for_prpd( #pkg022 # waveform[] (n,m); prpd[]: (n,3) or (n,2)
            waveform, 
            prpd, 
            percent_trigger_level=80.0
            ): 
    # Step 1: Validate input shapes
    if waveform.shape[0] != prpd.shape[0]:
        raise ValueError("Mismatch in number of waveforms and PRPD entries.")

    # Step 2: Process each waveform
    for i in range(waveform.shape[0]):
        wf = waveform[i]

        # Compute V_max, V_min, V_pk_abs, V_av_abs
        V_max = np.max(wf)
        V_min = np.min(wf)
        V_pk_abs = max(abs(V_max), abs(V_min))
        V_min_abs = min(abs(V_max), abs(V_min))

        # Calculate trigger level
        if (V_pk_abs - V_min_abs)/V_pk_abs < 0.5:
            trigger_level = V_pk_abs * 0.3
        else:
            trigger_level = V_pk_abs * (percent_trigger_level / 100.0)
            if trigger_level <= V_min_abs:
                trigger_level = V_min_abs * (percent_trigger_level / 100.0)

        # Find first crossing and determine sign
        prpd_sign = 0
        for sample in wf:
            if abs(sample) > trigger_level:
                prpd_sign = np.sign(sample)
                break

        # Update peak value in prpd[:, 0]
        prpd[i, 0] = V_pk_abs * prpd_sign

    return prpd

""" 20240901 """
def run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
            run_dir=f"/{home_user}/workspace64",  # dir_path of OEM executable: "/home/user/workspace64/"
            executable=daq_tool,	        # the name of OEM's executable
            channel_no=1, 					# channel_no=1,2,...,or 8
            sample_count=500,               # number of pulse waveform to be collected
            sampling_time=10,               # time of DAQ duration (second)
            gear=17,                        # gear: 1 or 0 
            trigger_val=1,                  # (mV)
            pulse_len=256,		# number of samples per pulse waveform
            pulse_tlen=64, 	    # number of samples before triggering point
            checking=0,			# 1: with self-health-checking; 0: without self-health_checking
            d_lpf=69.9,		# LPF, 0.1-69.9 MHz; >=70, filter bypass
            d_hpf=0.01,         # HPF, 0.1-69.9 MHz; >=70, filter bypass
            hd_hpf=0
            ):
    # Resolve the tilde to the user's home directory and construct the full executable path
    executable_path = os.path.expanduser(f"{run_dir}/{executable}")	# lhq_20250921

    # Check if the 'executable_path' or '.../bin/v5telescope_tool' exists
    if not os.path.exists(executable_path):
        print("Executable does not exist -- 'run_cmd_single_line'.")
        return False

    # Check and set execute permission if not already set
    current_permissions = os.stat(executable_path).st_mode
    if not (current_permissions & stat.S_IXUSR):  # Check if the user execute bit is set
        new_permissions = current_permissions | stat.S_IXUSR
        os.chmod(executable_path, new_permissions)

    # Construct the command with all parameters
    command = [
        executable_path,
        f"--channel_no={channel_no}",
        f"--sample_count={sample_count}",
        f"--sample_time={sampling_time}",
        f"--gear={gear}",
        f"--trigger_val={trigger_val}",
        f"--pulse_len={pulse_len}",
        f"--pulse_tlen={pulse_tlen}",
        f"--checking={checking}",
        f"--d_lpf={d_lpf}",
        f"--d_hpf={d_hpf}",
        f"--hd_hpf={hd_hpf}",
        "--ip_addr=192.168.1.100",
        "--port=5000"
    ]
    
    try:
        # Execute the 'command' (execute CMD-Line)
        mqtt_pub( #pkg019
                message=f"{ss_name}->ch{channel_no}: before DAQ",topic=mqtt_pub_topic)
        result = subprocess.run(command, check=True)
        mqtt_pub( #pkg019
                message=f"{ss_name}->ch{channel_no}: DAQ_result= '{result}'",topic=mqtt_pub_topic)
        # time.sleep(sampling_time)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        # Handle errors in the subprocess
        mqtt_pub( #pkg019
                message=f"{ss_name}->ch{channel_no}: err causing sleep({sampling_time})",topic=mqtt_pub_topic)
        # time.sleep(sampling_time)
        print(f"Error in 'run_cmd_single_line()': {e} E06_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E06")
        raise RestartProgram("DAQ Error Exception Caused Restart of mr_main.py in run_cmd_single_line()")
        # return False	# This is harmless but should be removed to keep the code clean.

""" To be called in 'ch_process()' """
""" 20240901 """
def run_cmdB( #pkg012                       # run 4 times 'run_cmd_single_line()'; 't_daq' is the actual accumulated time of data acquisation
            run_dir=bin_dir,	            # dir for executable from OEM: "/home/user/workspace64/"
            executable=daq_tool,            # The name of the OEM's excutable
            channel_no=1,  					# the channel_number of current data collection
            # 1st data collection
            sample_count_1=500, 			# number of pulses
            sampling_time_1=10,             # sampling duration
            gear_1=0,                       # gear_1
            trigger_val_1=2,                # trigger_val_1
            # 2nd data collection
            sample_count_2=500, 		    # number of pulses
            sampling_time_2=10,             # sampling duration
            gear_2=0,                       # gear_2
            trigger_val_2=2,                # trigger_val_2
            # 3rd data collection 
            sample_count_3=500, 		    # number of pulses
            sampling_time_3=10,             # sampling duration
            gear_3=0,                       # gear_3
            trigger_val_3=2,                # trigger_val_3
            # 4th data collection 
            sample_count_4=500, 		    # number of pulses
            sampling_time_4=10,             # sampling duration
            gear_4=0,                       # gear_4
            trigger_val_4=2,                # trigger_val_4
            # For all data collection
            pulse_len=256,	        # number of samples per pulse waveform
            pulse_tlen=32,			# number of samples before triggering point
            checking=0,				# SHC 1: with self-health-checking; 0: without self-health-checking
            d_lpf=69.9,			# LPF, 0.1-69.9 MHz; >=70, filter bypass
            d_hpf=0.1,          # HPF, 0.1-69.9 MHz; >=70, filter bypass
            hd_hpf=0
            ):		

    executable_path = os.path.expanduser(f"{run_dir}/{executable}")	# '.../bin/v5telescope_tool'
    prpd_path = f"{run_dir}/data/ch{channel_no}_prpd.csv"			# '.../data/ch1_prpd.csv'
    waveform_path = f"{run_dir}/data/ch{channel_no}_waveform.csv"	# '.../data/ch1_waveform.csv'
    result_path = f"{run_dir}/data/ch{channel_no}_result.json"	    # '.../data/ch1_result.json' #lhq_20251009
    t_daq = 0.0
    
    # Check if the "executable_path" or '.../bin/v5telescope_tool' exists
    if not os.path.exists(executable_path):
        print("Executable does not exist -- 'run_cmdB'.")
        return -1.0
        
    run_1 = run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
                    run_dir=run_dir, 	# dir_path of OEM executable: "/home/user/workspace64/"
                    executable=executable,	        # the name of OEM's executable
                    channel_no=channel_no, 			# channel_no=1,2,...,or 8
                    sample_count=sample_count_1,    # number of pulse waveform to be collected
                    sampling_time=sampling_time_1,  # time of DAQ duration (second)
                    gear=gear_1,                    # gear: 1 or 0 
                    trigger_val=trigger_val_1,      # (mV)
                    pulse_len=pulse_len,        # number of samples per pulse waveform
                    pulse_tlen=pulse_tlen,		# number of samples before triggering point
                    checking=checking,			# 1: with self-health-checking; 0: without self-health_checking
                    d_lpf=d_lpf,				# LPF, 0.1-69.9 MHz; >=70, filter bypass
                    d_hpf=d_hpf,                  # HPF, 0.1-69.9 MHz; >=70, filter bypass
                    hd_hpf=hd_hpf                  # lna is used for hd_hpf in settings.json
                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    prpd1, waveform1 = read_prpd_waveform_file( #pkg015           # read *prpd.csv and *waveform.csv at one time
                                    run_dir,                # "/home/user/workspace64/
                                    channel_no=channel_no,  # channel_no of current channel
                                    pulse_len=pulse_len     # number of samples per pulse/waveform
                                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    
    # t_daq = read_result_loose(result_path=result_path, item="delt_t") or 0.0 #lhq_20251009
    t_daq = read_result(result_path=result_path, item="delta_t") or 0.0 #lhq_20251009    
    print ("lhq003 =====================================================================> t_daq = ", t_daq)
    # ~ #time.sleep(2)
    
    run_2 = run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
                    run_dir=run_dir, 	# dir_path of OEM executable: "/home/user/workspace64/"
                    executable=executable,	        # the name of OEM's executable
                    channel_no=channel_no, 			# channel_no=1,2,...,or 8
                    sample_count=sample_count_2,    # number of pulse waveform to be collected 
                    sampling_time=sampling_time_2,  # time of DAQ duration (second) 
                    gear=gear_2,                    # gear: 1 or 0   
                    trigger_val=trigger_val_2,      # (mV) 
                    pulse_len=pulse_len,        # number of samples per pulse waveform
                    pulse_tlen=pulse_tlen,		# number of samples before triggering point
                    checking=checking,			# 1: with self-health-checking; 0: without self-health_checking
                    d_lpf=d_lpf,				# LPF, 0.1-69.9 MHz; >=70, filter bypass
                    d_hpf=d_hpf,                  # HPF, 0.1-69.9 MHz; >=70, filter bypass
                    hd_hpf=hd_hpf                  # lna is used for hd_hpf in settings.json
                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    prpd2, waveform2 = read_prpd_waveform_file( #pkg015     # read *prpd.csv and *waveform.csv at one time
                                    run_dir,                # "/home/user/workspace64/ 
                                    channel_no=channel_no,  # channel_no of current channel 
                                    pulse_len=pulse_len     # number of samples per pulse/waveform
                                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    
    t_daq += read_result(result_path=result_path, item="delta_t") or 0.0 #lhq_20251009   
    # input("Press 'g' to continue: ")
    print ("lhq004 =====================================================================> t_daq = ", t_daq)
    #time.sleep(2)
    
    run_3 = run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
                    run_dir=run_dir, 	# dir_path of OEM executable: "/home/user/workspace64/"
                    executable=executable,	        # the name of OEM's executable
                    channel_no=channel_no, 			# channel_no=1,2,...,or 8
                    sample_count=sample_count_3,    # number of pulse waveform to be collected 
                    sampling_time=sampling_time_3,  # time of DAQ duration (second) 
                    gear=gear_3,                    # gear: 1 or 0   
                    trigger_val=trigger_val_3,      # (mV) 
                    pulse_len=pulse_len,        # number of samples per pulse waveform
                    pulse_tlen=pulse_tlen,		# number of samples before triggering point
                    checking=checking,			# 1: with self-health-checking; 0: without self-health_checking
                    d_lpf=d_lpf,				# LPF, 0.1-69.9 MHz; >=70, filter bypass
                    d_hpf=d_hpf,                  # HPF, 0.1-69.9 MHz; >=70, filter bypass
                    hd_hpf=hd_hpf                  # lna is used for hd_hpf in settings.json
                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    prpd3, waveform3 = read_prpd_waveform_file( #pkg015     # read *prpd.csv and *waveform.csv at one time
                                    run_dir,                # "/home/user/workspace64/ 
                                    channel_no=channel_no,  # channel_no of current channel 
                                    pulse_len=pulse_len     # number of samples per pulse/waveform
                                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
                                    
    t_daq += read_result(result_path=result_path, item="delta_t") or 0.0 #lhq_20251009   
    print ("lhq005 =====================================================================> t_daq = ", t_daq)
    #time.sleep(2)
    
    run_4 = run_cmd_single_line( #pkg010       # run OEM's cmdline or executable
                    run_dir=run_dir, 	# dir_path of OEM executable: "/home/user/workspace64/"
                    executable=executable,	        # the name of OEM's executable
                    channel_no=channel_no, 			# channel_no=1,2,...,or 8
                    sample_count=sample_count_4,    # number of pulse waveform to be collected 
                    sampling_time=sampling_time_4,  # time of DAQ duration (second) 
                    gear=gear_4,                    # gear: 1 or 0   
                    trigger_val=trigger_val_4,      # (mV) 
                    pulse_len=pulse_len,        # number of samples per pulse waveform
                    pulse_tlen=pulse_tlen,		# number of samples before triggering point
                    checking=checking,			# 1: with self-health-checking; 0: without self-health_checking
                    d_lpf=d_lpf,				# LPF, 0.1-69.9 MHz; >=70, filter bypass
                    d_hpf=d_hpf,                  # HPF, 0.1-69.9 MHz; >=70, filter bypass
                    hd_hpf=hd_hpf                  # lna is used for hd_hpf in settings.json
                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    prpd4, waveform4 = read_prpd_waveform_file( #pkg015     # read *prpd.csv and *waveform.csv at one time
                                    run_dir,                # "/home/user/workspace64/ 
                                    channel_no=channel_no,  # channel_no of current channel 
                                    pulse_len=pulse_len     # number of samples per pulse/waveform
                                    )
    # ~ print("time.sleep(5)")
    # ~ time.sleep(5)
    t_daq += read_result(result_path=result_path, item="delta_t") or 0.0 #lhq_20251009   
    print ("lhq006 =====================================================================> t_daq = ", t_daq)
    #time.sleep(2)
    
    prpd = np.concatenate((prpd1, prpd2, prpd3, prpd4), axis=0) # axis=0 means prpd[n:3]
    if prpd.shape[0] < 25:
        ################################################################################
        prpd_default_path = f"/{home_user}/workspace64/prpd_default.csv"
        waveform_default_path = f"/{home_user}/workspace64/waveform_default.csv"
      
        print("##############################____________________Using prpr_default.py and waveform_default____________________##############################")
        # ~ print(f"##############################____________________prpd.shape[0] = {prpd.shape[0]}_______________________________##############################")
        # ~ print(f"##############################____________________prpd_default_path = {prpd_default_path}_______________________________##############################")
        # ~ print(f"##############################____________________waveform_default_path = {waveform_default_path}_______________________________##############################")
        
        prpd_default = read_prpd_file( #pkg017
                                file_path=prpd_default_path) # (n, 3)
                                
                                
        waveform_default = read_waveform_file( #pkg020
                                file_path=waveform_default_path, 
                                pulse_len=pulse_len) # (n, m)
        
                                
        waveform_default[:,:] *= 1000.0    # The the unit in waveform_default[] is V (Volt). It should be converted to mV
        
        # ~ csv_write(                  # write numpy array[] to *.csv; Concatenated *prpd.csv is still in '/home/user/workspace64/data/"
                # ~ prpd_path,          # prpd_path = f"{run_dir}/data/ch{channel_no}_prpd.csv"
                # ~ prpd_default        # concantenated prpd[]
                # ~ )
        csv_txt_array_write( #pkg016
                        file_path=prpd_path, 
                        a=prpd_default, 
                        transpose=False, 
                        df="{:.7f}", 
                        delimiter="\t"
                        ) 
                					
        # ~ csv_write(                  # write numpy array[] to *.csv; Stacked *waveform.csv is still in '/home/user/workspace64/data/"
                # ~ waveform_path,      # waveform_path = f"{run_dir}/data/ch{channel_no}_waveform.csv"
                # ~ waveform_default    # stacked waveform[]
                # ~ ) 
        csv_txt_array_write( #pkg016
                        file_path=waveform_path, 
                        a=waveform_default, 
                        transpose=False, 
                        df="{:.7f}", 
                        delimiter="\t"
                        ) 
                
        log_cm( #pkg018
            "The number of rows of prpd and waveform is less than 25, so default prpd and waveform are used")
        mqtt_pub( #pkg019
                message="The number of rows of prpd and waveform is less than 25, so default prpd and waveform are used", 
                topic=mqtt_pub_topic)
    else:
        ##################################################################################
        # ~ csv_write(              # write numpy array[] to *.csv; Concatenated *prpd.csv is still in '/home/user/workspace64/data/"
                # ~ prpd_path,      # prpd_path = f"{run_dir}/data/ch{channel_no}_prpd.csv"
                # ~ prpd            # concantenated prpd[]
                # ~ )
        csv_txt_array_write( #pkg016
                        file_path=prpd_path, 
                        a=prpd, 
                        transpose=False, 
                        df="{:.7f}", 
                        delimiter="\t"
                        ) 
                						
        # ~ print("waveform1.shape = ", waveform1.shape)
        # ~ print("waveform2.shape = ", waveform2.shape)
        # ~ print("waveform3.shape = ", waveform3.shape)
        # ~ print("waveform4.shape = ", waveform4.shape)
        
        waveform = np.concatenate((waveform1, waveform2, waveform3, waveform4), axis=0)
        # ~ csv_write(              # write numpy array[] to *.csv; Stacked *waveform.csv is still in '/home/user/workspace64/data/"
                # ~ waveform_path,  # waveform_path = f"{run_dir}/data/ch{channel_no}_waveform.csv"
                # ~ waveform        # stacked waveform[]
                # ~ )
        csv_txt_array_write( #pkg016
                        file_path=waveform_path, 
                        a=waveform, 
                        transpose=False, 
                        df="{:.7f}", 
                        delimiter="\t"
                        ) 
    
    
    print("t_daq ============================================================================================================================================================ ", t_daq)
    return t_daq    # 't_daq' is the actual accumulated time of data acquisation

# Update channelsinfo.json so we know if a channel is selected at Back-end
# To be called in 'main()' of '*_main_*.py' before start DAQ of a channel
# rev_20250923
def update_channelsinfo( #pkg003
        directory=bin_dir): # directory=bin_dir=f"/{home_user}/workspace64"
    if check_channelsinfo_changed( #kpg029
                            directory=directory):
        download_channelsinfo( #pkg028
                        directory=directory)
        print("In 'update_channelsinfo()', the 'channelsinfo.json' is downloaded")
    

""" Writing array into file with delimiter of '/t' """
""" To be called in 'read_data_fileB()' """
""" 20240901 """
# ~ def csv_write(          # write numpy array[] to *.csv;
            # ~ file_path,  # file_path
            # ~ data        # numpyarray[]
            # ~ ):
    # ~ #lhq_20250804
    # ~ try:
        # ~ if isinstance(data, np.ndarray):
            # ~ data = data.tolist()

        # ~ with open(file_path, 'w', newline='') as file:
            # ~ writer = csv.writer(
                # ~ file,
                # ~ delimiter='\t',
                # ~ quoting=csv.QUOTE_NONE,
                # ~ escapechar='\\'  # Needed when quoting is disabled
            # ~ )
            # ~ writer.writerows(data)

    # ~ except Exception as e:
        # ~ print(f"Error writing CSV to {file_path}: {e} E11______________________________________________________________________________________E11")


""" Use mp.genfromtxt() to write data into .csv file """
""" 20240904 """
# ~ def write_csvC(file_path, data):
    # ~ np.savetxt(file_path, data, delimiter=',', fmt='%f')

#####################################################################################################################
######################################## Manual Request Process  Start ##############################################

""" Check "-uploadrequested". If requested carry out DAQ. Then use "-uploadresponse" to upload newly acquired prpd.csv and waveform.csv """
""" 20250510 """
def manualrequest_process(): #pkg006
    global ch1_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-1"
    global ch2_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-2"
    global ch3_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-3"
    global ch4_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-4"
    global ch5_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-5"
    global ch6_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-6"
    global ch7_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-7"
    global ch8_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-8"
    global ch9_select #= f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-9" 
    
    global goblob_path #=f"/{home_user}/workspace64/gobloblinux64" #20260827
    global bin_dir #= f"/{home_user}/workspace64"  
    global ch1_dir #= f"/{home_user}/workspace64/ch1"
    global ch2_dir #= f"/{home_user}/workspace64/ch2"
    global ch3_dir #= f"/{home_user}/workspace64/ch3"
    global ch4_dir #= f"/{home_user}/workspace64/ch4"
    global ch5_dir #= f"/{home_user}/workspace64/ch5"
    global ch6_dir #= f"/{home_user}/workspace64/ch6"
    global ch7_dir #= f"/{home_user}/workspace64/ch7"
    global ch8_dir #= f"/{home_user}/workspace64/ch8"  
    
    # if channelsinfo changed, download 'channelsinfo.json'
    # update_channelsinfo()                               # directory=bin_dir=f"/{home_user}/workspace64"
    
    # if a channel is mentioned in 'channelsinfo.json', this channel's manualrequest should be processed
    if check_channel_info( #pkg004
                    ch=ch1_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch1_dir):
            print("Manual requeat channel-11111 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch1", upload_type="-uploadresponse")
            time.sleep(2)
            
    if check_channel_info( #pkg004
                    ch=ch2_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch2_dir):
            print("Manual requeat channel-22222 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch2", upload_type="-uploadresponse")
            time.sleep(2)
            
    if check_channel_info( #pkg004
                    ch=ch3_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch3_dir):
            print("Manual requeat channel-33333 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch3", upload_type="-uploadresponse")
            time.sleep(2)

    if check_channel_info( #pkg004
                    ch=ch4_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch4_dir):
            print("Manual requeat channel-44444 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch4", upload_type="-uploadresponse")
            time.sleep(2)

    if check_channel_info( #pkg004
                    ch=ch5_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch5_dir):
            print("Manual requeat channel-55555 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch5", upload_type="-uploadresponse")
            time.sleep(2)

    if check_channel_info( #pkg004
                    ch=ch6_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch6_dir):
            print("Manual requeat channel-66666 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch6", upload_type="-uploadresponse")
            time.sleep(2)
       
    if check_channel_info( #pkg004
                    ch=ch7_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with 'gobloblinux64 -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch7_dir):
            print("Manual requeat channel-77777 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch7", upload_type="-uploadresponse")
            time.sleep(2)
        
    if check_channel_info( #pkg004
                    ch=ch8_select, dir=bin_dir):  #(ch="STN/TESTSTATION-4/SWB/TESTBOARD-1/PNL/TESTPANEL-6", dir=bin_dir)
        # if manualrequest exists, do a data acquization and upload with ' -uploadresponse'; normally use 'gobloblinux64 -uploaddata'
        if check_manualrequest_exists( #pkg031
                                executable_path=goblob_path, pwd_dir=ch8_dir):
            print("Manual requeat channel-88888 $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")
            ch_process( #kpg005
                    ch_name="ch8", upload_type="-uploadresponse")
            time.sleep(2)
        
    return "manualrequest_process()"
    
    
""" Check if the mqnualrequest exists at Back-end """
""" 20250510  """
def check_manualrequest_exists( #pkg031
                        executable_path=goblob_path, 
                        pwd_dir=ch1_dir): # bin_dir=f"/{home_user}/workspace64"
    try:
        # Run the command and capture its output
        output = subprocess.check_output([executable_path, "-uploadrequested"], stderr=subprocess.STDOUT, text=True, cwd=pwd_dir)

        # Process the output
        if output.strip() == "true":
            return True
        elif output.strip() == "false":
            return False
        else:
            print("Unexpected output 'fun -> check_manualrequest_existing()':", output)
            return None
    except subprocess.CalledProcessError as e:
        print("Error executing command 'fun -> check_channelsinfo_changed()':", e.output)
        return None


""" Executes manualrequest_process() every minute for n_s seconds. """
""" 20250514  """
def run_manualrequest_process( #pkg032
                        n_s=60):
    """
    Executes manualrequest_process() every minute for n_s seconds.
    Default n_s is 60 seconds (1 minute).
    """

    # ~ def manualrequest_process():
        # ~ print("manualrequest_process() executed")

    # Convert total seconds to number of minutes (round up to cover partial minutes)
    n_m = (n_s + 59) // 60

    print(f"Running manualrequest_process() every minute for {n_m} times...")

    # Execute manualrequest_process() every minute for n_m times
    for i in range(n_m):
        print(f"Execution {i+1} of {n_m}")
        manualrequest_process()
        if i < n_m - 1:
            time.sleep(60)  # wait for 1 minute (skip sleep after last execution)

    print("Finished all executions.")

######################################## Manual Request Process  End ################################################
#####################################################################################################################


#####################################################################################################################  
############################################### START of reduced_waveform() #########################################
def reduced_waveform( #pkg026    # reduce number of waveforms; only keep the representative waveform of each cluster; the reduction is according to "sensor-ai-cluster.json"
        waveform_file_path: str = f"/{home_user}/workspace64/ch1/waveform.csv",               # waveform_file_path = os.path.join(data_dir, waveform_fn); 'home/user/workspace64/ch1/waveform.csv'
        sensor_ai_cluster_json_path: str = f"/{home_user}/workspace64/ch1/sensor-ai-cluster.json",    # sensor_ai_json_path = os.path.join(data_dir, "sensor-ai-cluster.json"); 'home/user/workspace64/ch1/sensor-ai-cluster.json'
        ) -> int:
    """
    Trim the waveform CSV so it keeps only rows referenced in the JSON’s
    `default_index` dictionary, overwrite the CSV with the reduced version,
    and return the number of rows kept.

    Returns
    -------
    int
        The number of rows written back to the CSV (len(default_index)).
    """
    # 1. Load waveform file
    wf = _read_waveform_csv(waveform_file_path)  # shape (m, n)

    # 2. Remove the original file (will be re-created later)
    os.remove(waveform_file_path)

    # 3. Parse JSON
    with open(sensor_ai_cluster_json_path, "r", encoding="utf-8") as jf:
        try:
            default_index = json.load(jf)["default_index"]
        except (KeyError, TypeError):
            raise KeyError(
                f'"default_index" not found or not a dict in {sensor_ai_cluster_json_path}'
            )

    # 4. Collect row indices, de-duplicate while preserving order
    row_indices = _unique_preserve_order([int(v) for v in default_index.values()])
    num_new_waveforms = len(row_indices)

    # 5. Bounds check
    m = wf.shape[0]
    bad = [idx for idx in row_indices if idx < 0 or idx >= m]
    if bad:
        raise IndexError(
            f"Row index/indices {bad} out of bounds for waveform array with {m} rows."
        )

    # 6. Vectorised row selection
    reduced_wf = wf[row_indices]  # shape (num_new_waveforms, n)

    # 7. Save back as comma-separated CSV
    np.savetxt(waveform_file_path, reduced_wf, delimiter="\t", fmt="%.10g") #lhq_20251016 for reduced_wf.csv delimiter of "\t" should be used, not ","

    # 8. Return count
    return num_new_waveforms
    
def _read_waveform_csv(path: str) -> np.ndarray:
    """
    Read a “waveform CSV” whose values may be separated by
    spaces, tabs, or commas, returning a 2-D float NumPy array.

    The file content is first normalised so NumPy can treat all
    delimiters as whitespace.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    # Normalise delimiters: comma → space, tab stays whitespace
    normalised = raw.replace(",", " ")
    data = np.genfromtxt(StringIO(normalised), delimiter=None)  # None ⇒ any whitespace

    if data.ndim == 1:  # handle single-row files so we still get (m, n)
        data = data[np.newaxis, :]
    return data
    
def _unique_preserve_order(seq: List[int]) -> List[int]:
    """Return list(seq) with duplicates removed, preserving first occurrence order."""
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out    
#####################################################################################################################  
############################################### END of reduced_waveform() ###########################################
#####################################################################################################################


def sync_bandwidth_saving( #pkg033
                    settings_path=f"/{home_user}/workspace64/ch1/settings.json", meta_path=f"/{home_user}/workspace64/ch1/meta.json"):
    # Load settings.json
    with open(settings_path, 'r') as settings_file:
        settings_data = json.load(settings_file)

    # Load meta.json
    with open(meta_path, 'r') as meta_file:
        meta_data = json.load(meta_file)

    # Update meta.json's "bandwidth-saving" to match settings.json
    if "bandwidth-saving" in settings_data:
        meta_data["bandwidth-saving"] = settings_data["bandwidth-saving"]

        # Save the updated meta.json
        with open(meta_path, 'w') as meta_file:
            json.dump(meta_data, meta_file, indent=4)
    else:
        print('"bandwidth-saving" key not found in settings.json')
        
        
def bandwidth_saving_true( #pkg025   # bandwidth_saving is downloaded in settings.json and is synchronized to meta.json via sync_bandwidth_saving()
                meta_file_path=f"/{home_user}/workspace64/ch1/meta.json"
                ):
    try:
        with open(meta_file_path, 'r') as file:
            data = json.load(file)
        return data.get("bandwidth-saving", False) is True
    except Exception as e:
        print(f"Error reading {meta_file_path}: {e} E07_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E07")
        return False

########################################################################
# cleanup_channel_folder
#import os
#import re
from collections import defaultdict
#from typing import Tuple, List

def cleanup_channel_folder( #pkg006
    folder: str,                    # folder=f"/{home_user}/workspace64/ch2",
    channel: str = "ch1",           # channel="ch2",
    size_limit_mb: int = 2000       # size_limit_mb=100
    ) -> Tuple[int, int, List[str]]:
    """
    Keep the total size of `folder` under `size_limit_mb` MB by deleting
    1/3 of the oldest files that match the pattern:
        YYYYMMDD_HHMMSS_<channel>_prpd.csv
        YYYYMMDD_HHMMSS_<channel>_result.json
        YYYYMMDD_HHMMSS_<channel>_waveform.csv
    and also delete all files matching:
        settings.json_<N>  (where N is an integer)
    
    Parameters
    ----------
    folder : str
        Path to the channel folder, e.g. "/ch1" or "/home/pi/ch1".
    channel : str, default="ch1"
        Channel name that appears in the filename, e.g. "ch1", "ch2".
    size_limit_mb : int, default=2000
        Size limit in megabytes.
    
    Returns
    -------
    before_bytes : int
        Folder size (bytes) before deletion.
    after_bytes : int
        Folder size (bytes) after deletion.
    deleted_files : list of str
        Full paths of files that were deleted.
    """
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"{folder!r} is not a directory")
    
    # Helper: compute total folder size (all regular files)
    def get_folder_size(path: str) -> int:
        total = 0
        for entry in os.scandir(path):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except FileNotFoundError:
                    # File might disappear between scan and stat; ignore.
                    pass
        return total
    
    size_limit_bytes = size_limit_mb * 1024 * 1024
    before_bytes = get_folder_size(folder)
    
    # If under limit, do nothing
    if before_bytes <= size_limit_bytes:
        return before_bytes, before_bytes, []
    
    # Pattern for timestamped files we are allowed to delete
    # Example: 20251202_075517_ch1_prpd.csv
    # Groups:
    #   1: YYYYMMDD
    #   2: HHMMSS
    #   3: type (prpd.csv / result.json / waveform.csv)
    pattern_timestamped = re.compile(
        rf"^(\d{{8}})_(\d{{6}})_{re.escape(channel)}_"
        r"(prpd\.csv|result\.json|waveform\.csv)$"
    )
    
    # Pattern for settings files without timestamps
    # Example: settings.json_1, settings.json_10
    pattern_settings = re.compile(r"^settings\.json_\d+$")
    
    # Group files by timestamp so we delete whole "measurement sets"
    sets_by_timestamp = defaultdict(list)
    settings_files = []
    
    for entry in os.scandir(folder):
        if not entry.is_file():
            continue
        
        # Check if it's a timestamped measurement file
        m = pattern_timestamped.match(entry.name)
        if m:
            date_str, time_str, _ = m.group(1), m.group(2), m.group(3)
            ts_key = f"{date_str}_{time_str}"  # e.g. "20251202_075517"
            sets_by_timestamp[ts_key].append(entry.path)
            continue
        
        # Check if it's a settings file
        if pattern_settings.match(entry.name):
            settings_files.append(entry.path)
    
    if not sets_by_timestamp:
        # Nothing matching the pattern; we cannot free space using this rule
        return before_bytes, before_bytes, []
    
    # Sort timestamps (oldest first, because YYYYMMDD_HHMMSS is lexicographically ordered)
    sorted_ts = sorted(sets_by_timestamp.keys())
    n_sets = len(sorted_ts)
    
    # Number of sets to delete: 1/3 of all sets, at least 1
    sets_to_delete_count = max(1, n_sets // 3)
    deleted_files = []
    
    # Delete the oldest timestamped sets
    for ts in sorted_ts[:sets_to_delete_count]:
        for path in sets_by_timestamp[ts]:
            try:
                os.remove(path)
                deleted_files.append(path)
            except FileNotFoundError:
                # Already gone; skip
                pass
            except PermissionError:
                # Cannot delete; skip and continue
                pass
    
    # Delete all settings files
    for path in settings_files:
        try:
            os.remove(path)
            deleted_files.append(path)
        except FileNotFoundError:
            # Already gone; skip
            pass
        except PermissionError:
            # Cannot delete; skip and continue
            pass
    
    after_bytes = get_folder_size(folder)
    return before_bytes, after_bytes, deleted_files

################################################################################################################
#lhq_20260430 csv_txt_array_read_write package BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB
def csv_txt_array_read( #pkg023
                    file_path, 
                    transpose=False, 
                    left_n=0):
    """
    Read a delimited text/csv file into a NumPy 2D array.

    Supports:
      - Delimiters: comma (','), tab ('\\t'), or space (' ') — auto-detected
      - Lines optionally wrapped in double quotes, e.g. "1.1,1.2,1.3"
      - Numbers in standard or scientific notation (e.g. 1.3E1, 2.5e-3)

    Parameters
    ----------
    file_path : str
        Path to the .txt or .csv file.
    transpose : bool, optional (default=False)
        If True, transpose the full array before column slicing.
    left_n : int, optional (default=0)
        Number of leftmost columns to keep after optional transpose.
        0 means keep all columns.

    Returns
    -------
    a        : np.ndarray   2D array of shape (n_of_r, n_of_c)
    n_of_r   : int          Rows in the returned array
    n_of_c   : int          Columns in the returned array
    n_of_r0  : int          Rows in the originally read array (before transpose/slice)
    n_of_c0  : int          Columns in the originally read array (before transpose/slice)

    Raises
    ------
    ValueError  If left_n exceeds the number of available columns after transpose.
    IOError     If the file cannot be opened or is empty.
    """

    # ------------------------------------------------------------------
    # Inner helper: strip surrounding double-quotes from a single line
    # ------------------------------------------------------------------
    def _strip_quotes(line):
        line = line.strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        return line

    # ------------------------------------------------------------------
    # Inner helper: auto-detect delimiter from the first non-empty line
    # ------------------------------------------------------------------
    def _detect_delimiter(sample_line):
        if '\t' in sample_line:
            return '\t'
        if ',' in sample_line:
            return ','
        return ' '   # fallback to space

    # ------------------------------------------------------------------
    # Inner helper: parse a single line into a list of floats
    # ------------------------------------------------------------------
    def _parse_line(line, delimiter):
        line = _strip_quotes(line)
        if delimiter == ' ':
            # split() handles multiple consecutive spaces
            parts = line.split()
        else:
            parts = line.split(delimiter)
        return [float(p.strip()) for p in parts if p.strip() != '']

    # ------------------------------------------------------------------
    # Read file
    # ------------------------------------------------------------------
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_lines = f.readlines()
    except OSError as e:
        raise IOError(f"Cannot open file '{file_path}': {e} E08_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E08")

    # Filter out completely blank lines
    non_empty_lines = [ln for ln in raw_lines if ln.strip()]

    if not non_empty_lines:
        raise IOError(f"File '{file_path}' is empty or contains no data.")

    # Detect delimiter from the first content line (after quote-stripping)
    delimiter = _detect_delimiter(_strip_quotes(non_empty_lines[0]))

    # Parse every line into rows of floats
    data_rows = [_parse_line(ln, delimiter) for ln in non_empty_lines]

    # Validate that all rows have the same number of columns
    col_counts = [len(row) for row in data_rows]
    if len(set(col_counts)) != 1:
        raise ValueError(
            f"Inconsistent column counts across rows: {set(col_counts)}. "
            "All rows must have the same number of values."
        )

    # Build the full numpy array
    full_array = np.array(data_rows, dtype=float)

    # Record original dimensions (always the raw file shape)
    n_of_r0, n_of_c0 = full_array.shape

    # ------------------------------------------------------------------
    # Step 1: optional transpose
    # ------------------------------------------------------------------
    a = full_array.T if transpose else full_array

    # ------------------------------------------------------------------
    # Step 2: optional column slice
    # ------------------------------------------------------------------
    if left_n > 0:
        if left_n > a.shape[1]:
            raise ValueError(
                f"left_n={left_n} exceeds the number of available columns "
                f"({a.shape[1]}) after {'transposing' if transpose else 'reading'}."
            )
        a = a[:, :left_n]

    n_of_r, n_of_c = a.shape

    return a, n_of_r, n_of_c, n_of_r0, n_of_c0


def csv_txt_array_write( #pkg016
                file_path, 
                a, 
                transpose=False, 
                df="{:.7f}", 
                delimiter=","):
    """
    Write a NumPy 2D array to a delimited text/csv file.

    Parameters
    ----------
    file_path : str
        Path to the output .txt or .csv file. Parent directories are created
        automatically if they do not exist. Existing files are overwritten.
    a : np.ndarray
        2D NumPy array to write.
    transpose : bool, optional (default=False)
        If True, transpose ``a`` before writing.
    df : str, optional (default="{:.7f}")
        Python format string for each number.
        Examples:
          "{:.7f}"  → fixed-point, 7 decimal places  e.g.  3.1415927
          "{:.3f}"  → fixed-point, 3 decimal places  e.g.  3.142
          "{:.4e}"  → scientific, 4 decimal places   e.g.  3.1416e+00
          "{:.6E}"  → scientific uppercase            e.g.  3.141593E+00
          "{:.5g}"  → shortest of fixed/scientific   e.g.  3.1416
    delimiter : str, optional (default="\\t")
        Column separator written between values: "\\t", ",", or " ".

    Returns
    -------
    None

    Raises
    ------
    ValueError  If ``a`` is not a 2D NumPy array.
    ValueError  If ``df`` is not a valid Python float format string.
    ValueError  If ``delimiter`` is not one of "\\t", ",", or " ".
    IOError     If the file cannot be written.
    """

    # ------------------------------------------------------------------
    # Inner helper: validate that df is a usable float format string
    # ------------------------------------------------------------------
    def _validate_format(fmt):
        try:
            result = fmt.format(3.14159)
            float(result)   # ensure the formatted value is still numeric
        except (ValueError, KeyError, IndexError) as e:
            raise ValueError(
                f"df='{fmt}' is not a valid Python float format string. "
                f"Error: {e} E09_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E09"
                "Examples of valid formats: '{:.7f}', '{:.4e}', '{:.5g}'."
            )

    # ------------------------------------------------------------------
    # Inner helper: validate delimiter choice
    # ------------------------------------------------------------------
    def _validate_delimiter(dlm):
        if dlm not in ('\t', ',', ' '):
            raise ValueError(
                f"delimiter='{dlm}' is not supported. "
                "Choose one of: '\\t' (tab), ',' (comma), ' ' (space)."
            )

    # ------------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------------
    if not isinstance(a, np.ndarray) or a.ndim != 2:
        raise ValueError(
            f"'a' must be a 2D NumPy array, "
            f"got type={type(a).__name__}"
            + (f" with ndim={a.ndim}" if isinstance(a, np.ndarray) else "") + "."
        )

    _validate_format(df)
    _validate_delimiter(delimiter)

    # ------------------------------------------------------------------
    # Step 1: optional transpose
    # ------------------------------------------------------------------
    out = a.T if transpose else a

    # ------------------------------------------------------------------
    # Step 2: format and write
    # ------------------------------------------------------------------
    try:
        # Create parent directories if needed
        parent = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(parent, exist_ok=True)

        with open(file_path, 'w', encoding='utf-8') as f:
            for row in out:
                line = delimiter.join(df.format(val) for val in row)
                f.write(line + '\n')

    except OSError as e:
        raise IOError(f"Cannot write to file '{file_path}': {e}  E10_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE_E10")

#lhq_20260430 csv_txt_array_read_write package EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE
################################################################################################################

def main(): 
    ####################################################################
    # for debugging
    prpd_path=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/prpd_test.csv"
    waveform_path=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/waveform_test.csv"
    file_basepath=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_mr_pkg"

    prpd_data, _, _, _, _ = csv_txt_array_read( #pkg023
                                        file_path=prpd_path, 
                                        transpose=False, 
                                        left_n=2)   # True: shape (2,n) -> shape (n, 2); False: original shape
    waveform_data, _, _, _, _ = csv_txt_array_read( #pkg023
                                        file_path=waveform_path, 
                                        transpose=False, 
                                        left_n=0)

    predict_string = tf_pd_predict( #ai000                           # This function is for PD prediction and 'return predict_string+"; "+version'
                                    prpd_data,                      # [prpd_data:np.array,]: input prpd[], shape (n,2)
                                    waveform_data,                  # [waveform_data:np.array,]: input waveform[]
                                    class_labels,                   # [class_labels,]: class_labels=['Internal', 'Noise', 'Shc'] 
                                    file_basepath,                  # [file_basepath,]: file_basepath should be basepath without '.csv' to form file_path: for saving splitted prpd_rs and waveform_data; f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER"
                                    n_of_c=0,                       # [n_of_c=4,]: # Number of clusters. If 0, determine optimal number via silhouette analysis: int
                                    n_max=6,                        # [n_max=8,]: # Maximum clusters to consider when determining optimal cluster count: int
                                    trigger_pct = resample_level,   # [trigger_pct = 60.0,]: percentage used in resample_for_prpd(...percent_trigger_level...) to determine trigger level in resampline (10.0,99.0)
                                    time_features=True,             # [time_features=True,]: Whether to include time-domain features in hybrid_waveform_clustering(): bool
                                    freq_weight=0.5,                # [freq_weight=0.5,]: Weight for frequency-domain features (0.0-1.0) in hybrid_waveform_clustering(): float
                                    debugging=True,                 # [debugging=True]: If splitted prpd[], (2,n) & waveform[] should be saved and prpd_ds[], (32x32) should be ploted and displayed;  
                                    t_daq=20.0                      # lhq_20251009, t_daq is the real daq time (4 times) used to calculate the "RepRate" of panel 
                                    )                               # file_basepath=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ"; filepath: f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/LHQ_3_prpd.csv"

    print("predict_string = ", predict_string)
    
    ####################################################################
    
    prpd_path=f"/{home_user}/workspace64/pd_prediction_pkg/TEST_FOLDER/prpd.csv"
    
    auto_trigger_val_1 = trigger_value_detect( #pkg011
        prpd_path="prpd_default.csv",       # input prpd.csv (n,3) or (2,n)
        y_value=0.50,                       # the x-value of blue curve at y equals y_value will be the trigger_value
        debug=True                          # True: show the graph
        )
			
    print(f"auto_trigger_val = {auto_trigger_val_1} mV")
    
    ####################################################################
    copy_history_data( #pkg000
        source_path=f"/{home_user}/workspace64/ch1",
        destination_path=f"/{home_user}/history_data/ch1",
        deletion=True
        )
    print("Available data is coppied to the destination_dir")
    
if __name__ == "__main__":
    main()
