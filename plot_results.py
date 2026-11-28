"""Plot actual evaluation outputs; never generates demonstration medical results."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True)
    args=p.parse_args()
    root=Path(args.results)
    d=pd.read_csv(root/"interval_predictions.csv")
    s=pd.read_csv(root/"subgroups.csv")
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    ax.scatter(d.boneage,d.prediction,s=10,alpha=.35,color="#234B67",rasterized=True)
    top=float(max(d.boneage.max(),d.prediction.max()))
    ax.plot([0,top],[0,top],color="#555555",linestyle="--",linewidth=1)
    ax.set(xlabel="Reference bone age (months)",ylabel="Predicted bone age (months)",title="Held-out point predictions")
    fig.savefig(root/"predicted_vs_reference.png",dpi=200);plt.close(fig)
    g=s[(s.dimension=="sex")&(~s.suppressed)].copy()
    if g.empty:
        print("Sex coverage plot skipped: all sex groups are below the reporting minimum")
        return
    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
    x=np.arange(len(g))
    ax.bar(x-.18,g.global_coverage,.34,label="Global calibration",color="#234B67")
    ax.bar(x+.18,g.sex_coverage,.34,label="Calibration within recorded sex",color="#77A9A1")
    import json
    alpha=json.loads((root/"metrics.json").read_text())["alpha"]
    ax.axhline(1-alpha,color="#555555",linestyle="--",label=f"Nominal {100*(1-alpha):g}%")
    ax.set_xticks(x,[f"Recorded male = {v}\nn = {int(n)}" for v,n in zip(g.value,g.n)])
    ax.set(ylabel="Empirical test coverage",ylim=(0,1.04),title="Interval coverage by recorded sex")
    ax.legend(fontsize=8,loc="lower right")
    fig.savefig(root/"coverage_by_sex.png",dpi=200);plt.close(fig)

if __name__=="__main__": main()
