"""Portable configuration derived from a selected execution log; see CONFIG_PROVENANCE.json."""
import json
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
config=json.loads((HERE/"c3vd_template.json").read_text())
sequence=os.environ.get("MGE_SEQUENCE","cecum_t1_b")
config["data"]["sequence"]=sequence
config["data"]["basedir"]=os.environ.get("MGE_DATA_ROOT",str(HERE.parent/"data/c3vd"))
config["data"]["gradslam_data_cfg"]=os.environ.get("MGE_DATA_CONFIG",str(HERE/"data/c3vd"/(sequence+".yaml")))
config["workdir"]=os.environ.get("MGE_OUTPUT_ROOT",str(HERE.parent/"outputs"))
config["run_name"]="mge_c3vd_"+sequence.replace("/","_")
group_name="MGE-SLAM"
scene_name=sequence.replace("/","_")
