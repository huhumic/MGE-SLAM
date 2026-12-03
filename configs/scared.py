"""Portable configuration derived from a selected execution log; see CONFIG_PROVENANCE.json."""
import json
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
config=json.loads((HERE/"scared_template.json").read_text())
sequence=os.environ.get("MGE_SEQUENCE","dataset_1/keyframe_1")
config["data"]["sequence"]=sequence
config["data"]["basedir"]=os.environ.get("MGE_DATA_ROOT",str(HERE.parent/"data/scared"))
config["data"]["gradslam_data_cfg"]=os.environ.get("MGE_DATA_CONFIG",str(HERE/"data/scared.yaml"))
config["workdir"]=os.environ.get("MGE_OUTPUT_ROOT",str(HERE.parent/"outputs"))
config["run_name"]="mge_scared_"+sequence.replace("/","_")
group_name="MGE-SLAM"
scene_name=sequence.replace("/","_")
