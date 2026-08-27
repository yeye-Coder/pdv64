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
import subprocess
import time
import datetime
from datetime import datetime
import shutil
import json, re
import fnmatch
import glob
import numpy as np

from pdv_config import *
from pdv_pkg import * 

import traceback 

sys.path.append(ai_dir)
# from pd_identification_package_cnn import pd_predict




def main():
    print("This is main()")
    """ keep immediate history data """
    copy_history_data( #pkg000
        source_path=f"/{home_user}/workspace64/ch1", 
        destination_path=f"/{home_user}/history_data/ch1", 
        deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch2", destination_path=f"/{home_user}/history_data/ch2", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch3", destination_path=f"/{home_user}/history_data/ch3", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch4", destination_path=f"/{home_user}/history_data/ch4", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch5", destination_path=f"/{home_user}/history_data/ch5", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch6", destination_path=f"/{home_user}/history_data/ch6", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch7", destination_path=f"/{home_user}/history_data/ch7", deletion=True)
    copy_history_data(source_path=f"/{home_user}/workspace64/ch8", destination_path=f"/{home_user}/history_data/ch8", deletion=True)
    """ delete_days_ago(file_dir, fn_pattern_1="*prpd.csv", 
    fn_pattern_2="*waveform.csv", fn_pattern_3="*result.csv", num_of_days=30) """
    delete_days_ago( #pkg001
        ch1_dir, 
        num_of_days=number_of_days)
    delete_days_ago(ch2_dir, num_of_days=number_of_days)
    delete_days_ago(ch3_dir, num_of_days=number_of_days)
    delete_days_ago(ch4_dir, num_of_days=number_of_days)
    delete_days_ago(ch5_dir, num_of_days=number_of_days)
    delete_days_ago(ch6_dir, num_of_days=number_of_days)
    delete_days_ago(ch7_dir, num_of_days=number_of_days)
    delete_days_ago(ch8_dir, num_of_days=number_of_days)
    #delete_days_ago(ch9_dir, num_of_days=number_of_days)   #?_20250603
    delete_file_with_pattern( #pkg027
                        file_dir=".", 
                        name_pattern="*.json_*")
    delete_file_with_pattern(file_dir=f"/{home_user}/workspace64/log", name_pattern="*.txt")
    delete_file_with_pattern(file_dir=f"/{home_user}/workspace64/data", name_pattern="*.csv_*")
    delete_file_with_pattern(file_dir=f"/{home_user}/workspace64/data", name_pattern="*.json_*")
    time.sleep(1)
    while True:
        cycle_start = time.time()
        
        if internet_connected(): #pkg002
            print("Internat Connection is TRUE TRUE TRUE TRUE")
            update_channelsinfo() #pkg003   # update channelsinfo.json if Back-end channelsinfo.json is changed
            if check_channel_info( #pkg004
                    ch=ch1_select, 
                    dir=bin_dir): #ch_on(key="ch_1"): # ch1_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-1"
                print("Ch1 is on!")
                ch_process( #pkg005
                        ch_name="ch1", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process() #pkg006
            
            update_channelsinfo()
            if check_channel_info(ch=ch2_select, dir=bin_dir): #ch_on(key="ch_2"):
                ch_process(
                        ch_name="ch2", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch3_select, dir=bin_dir): #ch_on(key="ch_3"):
                ch_process(
                        ch_name="ch3", 
                        upload_type="-uploaddata")
                time.sleep(2)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch4_select, dir=bin_dir): #ch_on(key="ch_4"):
                ch_process(
                        ch_name="ch4", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch5_select, dir=bin_dir): #ch_on(key="ch_5"):
                ch_process(
                        ch_name="ch5", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch6_select, dir=bin_dir): #ch_on(key="ch_6"):
                ch_process(
                        ch_name="ch6", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch7_select, dir=bin_dir): #ch_on(key="ch_7"):
                ch_process(
                        ch_name="ch7", 
                        upload_type="-uploaddata")
                time.sleep(2)
                manualrequest_process()
            
            update_channelsinfo()
            if check_channel_info(ch=ch8_select, dir=bin_dir): #ch_on(key="ch_8"):
                ch_process(
                        ch_name="ch8", 
                        upload_type="-uploaddata")
                time.sleep(1)
                manualrequest_process()
            
            # ~ update_channelsinfo()
            # ~ if check_channel_info(ch=ch9_select, dir=bin_dir): #ch_on(key="ch_9"):
                # ~ ch_process(ch_name="ch9", upload_type="-uploaddata")
                # ~ time.sleep(2)
                # ~ manualrequest_process()

        else:
            print("Internat Connection is FALSE FALSE FALSE FALSE")
            time.sleep(1)
            print("Auto reconnect network. Network! Network! Network! Network! Network! Network! Network! Network! Network! Network! Network!")
        
        cycle_end = time.time()                      # record end timestamp
        elapsed = cycle_end - cycle_start            # time used (seconds)
        print(f"[Cycle time] ========================================> {elapsed:.3f} seconds")            
        
        upload_interval=read_channelsinfo_json( #pkg030
                            key="upload-interval")
        print("upload_interval = ", upload_interval)
        run_manualrequest_process( #pkg032
                            n_s=upload_interval)
        #time.sleep(upload_interval)
        print("\n"*6)

SCRIPT_PATH = os.path.abspath(__file__)						# SCRIPT_PATH = '/home/mr/workspace64/mr_main.py'
RESTART_DIR = os.path.dirname(os.path.abspath(__file__))	# RESTART_DIR = '/home/mr/workspace64'

if __name__ == "__main__":

    try:
        main()

    except RestartProgram as e:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{now_str}] === RESTART REQUEST in mr_main.py ===")
        print(f"Reason: {e}")
        time.sleep(2)
        print(f"[{now_str}] Restarting mr_main.py with a FRESH process...\n")

        # Change working directory before restart
        try:
            os.chdir(RESTART_DIR)
        except Exception as ch_e:
            print("Failed to chdir:", ch_e)

        mqtt_pub(message="Exception caused mr_main.py to restart!!!",
                 topic=mqtt_pub_topic)

        os.execv(sys.executable, [sys.executable, SCRIPT_PATH])

    except Exception as e:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{now_str}] === UNHANDLED EXCEPTION in mr_main.py ===")
        print(f"Exception: {e}")
        traceback.print_exc()
        time.sleep(2)
        print(f"[{now_str}] Restarting mr_main.py with a FRESH process...\n")

        # Change working directory before restart
        try:
            os.chdir(RESTART_DIR)
        except Exception as ch_e:
            print("Failed to chdir:", ch_e)

        os.execv(sys.executable, [sys.executable, SCRIPT_PATH])
