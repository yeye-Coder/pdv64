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

ss_name = "s1"
daq_tool = "pdvdaq" 	# This line may need to change according to the name of executable
home_user = "home/lhq/pdv64"


num = ss_name.lstrip("s")   # remove leading 's'
substation_id = f"TESTSTATION-{num}"

mqtt_pub_topic = f"{ss_name}/msg"

number_of_days = 7		# At start delete data 'number_of_days' ago. 0: all data to be deleted

default_dir = '.'


mqtt_pub_topic = f"{ss_name}/msg"

version = "project_version=1.1.7"

ai_dir = f"/{home_user}/workspace64/pd_prediction_pkg/"

goblob_path=f"/{home_user}/workspace64/gobloblinux64"
bin_dir = f"/{home_user}/workspace64"
ch1_dir = f"/{home_user}/workspace64/ch1"
ch2_dir = f"/{home_user}/workspace64/ch2"
ch3_dir = f"/{home_user}/workspace64/ch3"
ch4_dir = f"/{home_user}/workspace64/ch4"
ch5_dir = f"/{home_user}/workspace64/ch5"
ch6_dir = f"/{home_user}/workspace64/ch6"
ch7_dir = f"/{home_user}/workspace64/ch7"
ch8_dir = f"/{home_user}/workspace64/ch8"
data_dir = f"/{home_user}/workspace64/data"

ch1_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-1"
ch2_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-2"
ch3_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-3"
ch4_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-4"
ch5_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-5"
ch6_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-6"
ch7_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-7"
ch8_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-8"
# ch9_select = f"STN/{substation_id}/SWB/TESTBOARD-1/PNL/TESTPANEL-9"	#?_20250603


# substation_id = "TESTSTATION-1"         #"substation-id":"TESTSTATION-6"
switchgear_id = "TESTBOARD-1"           #"switchgear-id":"TESTBOARD-1"
panel_id = "TESTPANEL-1"                #"panel-id":"TESTPANEL-1"
sensor_id = "TESTSENSOR-1"              #"sensor-id":"TESTSENSOR-1"
sensor_type = "sensor type"             #"sensor-type":"sensor type"
bandwidth_saving = False                #"bandwidth-saving":false

sensor_factor = 1.001                   ### "sensor-factor":-2,"pdtypes-for-alarm":["Internal"]
resample_level = 85                     ### "resample-level":90, for resample_for_prpd(waveform_data, prpd_data1214, percent_trigger_level=resample_level) in '*_pkg_*.py' and 'lhq_ai_TF_pkg.py'

qmax_percent = 5                        #"qmax-percent":5
upload_interval_seconds = 900           #"upload-interval-seconds":900
sampling_rare_mhz = 250                 #"sampling-rate-mhz":250
daq_req = "undefined"                   #"daq-req":"undefined"
max_daq_d = 0                           #"max-daq-d":0
min_no_of_pulses = 1000                 #"min-no-of-pulses":1000
pulse_len = 256                        ### 20250320 "samples-per-waveform":256 # 1024=256 x 4 (ns)
pulse_tlen0 = 32                        #lhq_20250408 65 is the maximum ### 20250321 as back-end does not have this seeting, pre-trig is set to 32 for the time being
cluster_method = "kmeans"               #"cluster-method":"kmeans"

no_of_cluster = 1                       # 0: resample_for_prpd(); 1: resample_for_prpd_envelope() #lhq_20260301

cluster_threshold = 0.3                 ### "cluster-threshold": #lhq_20260302: trigger_value_detect(prpd_path="prpd.csv",fitting_range=0.3,departing_delta=0.1,debug=True) --- fitting_range
calibration_factor = 0.3               	### "calibration-factor":	#lhq_20260302: resample_for_prpd_envelope(waveform, prpd, threshold_fraction=0.3) --- threshold_fraction

oem = ""                                 #"oem":""
model = "To be defined"                 #"model":"To be defined"
manufactured_date = ""                  #"manufactured-date":""


gear_1 = 1				### "gear_1":0
trigger_val_1 = 2			### "trigger_val_1":2
sample_count_1 = 500			### "sample_count_1":500
sampling_time_1 = 10			### "sampling_time_1":10

gear_2 = 1				### "gear_2":0
trigger_val_2 = 2			### "trigger_val_2":2
sample_count_2 = 500			### "sample_count_2":500
sampling_time_2 = 10			### "sampling_time_2":10

gear_3 = 0				### "gear_3":0
trigger_val_3 = 20			### "trigger_val_3":2
sample_count_3 = 500   			### "sample_count_3":500
sampling_time_3 = 20			### "sampling_time_3":10

gear_4 = 0				### "gear_4":0
trigger_val_4 = 50			### "trigger_val_4":2
sample_count_4 = 500			### "sample_count_4":500
sampling_time_4 = 40			### "sampling_time_4":10

LPF = 49.9				### "LPF":69.9
HPF = 0.1				### "HPF":0.1
lna_value = True			#"lna": HD_HPF = 1 if lna_value is True else 0 if lna_value is False else None
HD_HPF = 1

def main(): 
	print(f"mqtt_pub_topic = {mqtt_pub_topic}")
    
if __name__ == "__main__":
    main()
