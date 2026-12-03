"""Evaluate corresponding W2C text trajectories with explicit legacy ATE and RPE."""
import argparse
import json
from trajectory_rpe import read_w2c, rpe
from legacy_ate import lu_evaluate_ate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt",required=True)
    parser.add_argument("--est",required=True)
    parser.add_argument("--delta",nargs="+",type=int,default=[1,8])
    args=parser.parse_args()
    gt,est=read_w2c(args.gt),read_w2c(args.est)
    if gt.shape!=est.shape:parser.error("GT and estimates must have identical corresponding frame lists")
    result={"pose_convention":"W2C", "legacy_ATE_mean_mm":lu_evaluate_ate(gt,est),
            "RPE":{str(delta):rpe(gt,est,delta) for delta in args.delta}}
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
