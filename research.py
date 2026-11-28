#!/usr/bin/env python3
"""Reproducible bone-age regression and calibration research CLI."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from core import (prepare, write_json, digest_file, training_stats, image_to_square,
                  validate_predictions, calibrate, interval_columns, subgroup_reports,
                  bootstrap_summary, coverage_deviation_summary)


def neural_imports():
    try:
        import torch
        import torchvision
        return torch, torchvision
    except ImportError as e:
        raise SystemExit("Training/prediction requires matching PyTorch and torchvision installations. See README.md.") from e


def load_manifest(path):
    df = pd.read_csv(path, dtype={"id":str, "group_id":str})
    required = {"id","path","boneage","male","group_id","split","pixel_hash"}
    if not required.issubset(df) or df.empty:
        raise ValueError("Invalid manifest")
    if df.id.duplicated().any() or df.group_id.duplicated().any() or df.pixel_hash.duplicated().any():
        raise ValueError("Manifest must contain one representative per duplicate/subject group")
    if set(df.split) != {"train","val","cal","test"}:
        raise ValueError("Manifest must contain the four frozen splits")
    return df


def set_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def model_factory(torch, vision, use_sex, pretrained):
    class BoneAgeNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            weights = vision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.cnn = vision.models.resnet18(weights=weights)
            n = self.cnn.fc.in_features
            self.cnn.fc = torch.nn.Identity()
            self.use_sex = use_sex
            if use_sex:
                self.sex = torch.nn.Sequential(torch.nn.Linear(1,16), torch.nn.ReLU())
            self.head = torch.nn.Sequential(torch.nn.Linear(n+(16 if use_sex else 0),128),
                                             torch.nn.ReLU(), torch.nn.Linear(128,1))
        def forward(self, image, male):
            x = self.cnn(image)
            if self.use_sex: x = torch.cat((x,self.sex(male.reshape(-1,1))),dim=1)
            return self.head(x).squeeze(1)
    return BoneAgeNet()


def dataset_factory(frame, torch, vision, size, mean, std, augment=False, shift="none"):
    class HandDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.rows = frame.reset_index(drop=True)
            steps = []
            if augment:
                steps += [vision.transforms.RandomAffine(degrees=10,translate=(.03,.03)),
                          vision.transforms.ColorJitter(brightness=.10,contrast=.10)]
            steps += [vision.transforms.ToTensor(),
                      vision.transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
            self.transform = vision.transforms.Compose(steps)
        def __len__(self): return len(self.rows)
        def __getitem__(self,index):
            row = self.rows.iloc[index]
            image = image_to_square(row.path,size)
            if shift == "blur": image = image.filter(ImageFilter.GaussianBlur(radius=1.0))
            if shift == "downsample":
                image = image.resize((max(1,size//4),max(1,size//4)),Image.Resampling.BILINEAR).resize((size,size),Image.Resampling.BILINEAR)
            return (self.transform(image), torch.tensor(float(row.male),dtype=torch.float32),
                    torch.tensor((float(row.boneage)-mean)/std,dtype=torch.float32))
    return HandDataset()


def loader_for(frame, args, torch, vision, mean, std, augment=False, shift="none"):
    dataset = dataset_factory(frame,torch,vision,args.size,mean,std,augment,shift)
    generator = torch.Generator().manual_seed(args.seed)
    # Workers=0 gives reproducible augmentation and works on Windows/Colab.
    return torch.utils.data.DataLoader(dataset,batch_size=args.batch_size,shuffle=augment,
                                       num_workers=0,generator=generator)


def predict_loader(model, loader, torch, device, mean, std):
    model.eval()
    chunks = []
    with torch.no_grad():
        for x, sex, _ in loader:
            p = model(x.to(device),sex.to(device)).cpu().numpy()*std+mean
            chunks.append(np.maximum(p,0))
    return np.concatenate(chunks)


def train(args):
    if min(args.epochs,args.patience,args.batch_size) < 1 or args.size < 64 or args.lr <= 0:
        raise ValueError("Positive epochs/patience/batch size/lr and image size at least 64 required")
    torch, vision = neural_imports()
    set_seed(args.seed,torch)
    frame = load_manifest(args.manifest)
    tr, val = frame[frame.split=="train"], frame[frame.split=="val"]
    mean,std = training_stats(frame)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"best.pt").exists(): raise ValueError("Use a new run directory; existing best.pt is frozen")
    model = model_factory(torch,vision,not args.image_only,not args.random_init).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loss_fn = torch.nn.SmoothL1Loss()
    train_loader = loader_for(tr,args,torch,vision,mean,std,augment=True)
    val_loader = loader_for(val,args,torch,vision,mean,std)
    config = vars(args).copy()
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ["torch","torchvision","numpy","pandas","Pillow"]}
    metadata = dict(config=config,versions=versions,manifest_sha256=digest_file(args.manifest),
                    source_sha256={f:digest_file(Path(__file__).parent/f) for f in ["research.py","core.py"]},
                    mean=mean,std=std,device=str(device),seed=args.seed,
                    use_sex=not args.image_only,size=args.size,
                    baseline_median=float(tr.boneage.median()),
                    baseline_sex_median={str(s):float(tr.loc[tr.male==s,"boneage"].median()) if (tr.male==s).any() else float(tr.boneage.median()) for s in [0,1]})
    write_json(out/"run_metadata.json",metadata)
    history,best,stale = [],float("inf"),0
    for epoch in range(1,args.epochs+1):
        model.train()
        total,n = 0.,0
        for x,sex,y in train_loader:
            x,sex,y = x.to(device),sex.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x,sex),y)
            if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total += loss.item()*len(y)
            n += len(y)
        pred = predict_loader(model,val_loader,torch,device,mean,std)
        mae = float(np.mean(np.abs(pred-val.boneage.to_numpy())))
        history.append(dict(epoch=epoch,train_loss=total/n,val_mae_months=mae))
        print(json.dumps(history[-1]),flush=True)
        if mae < best:
            best,stale = mae,0
            torch.save(dict(state_dict=model.state_dict(),metadata=metadata,best_epoch=epoch,
                            validation_mae=mae),out/"best.pt")
        else: stale+=1
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        if stale >= args.patience: break
    print(f"Saved validation-selected checkpoint to {out/'best.pt'}; calibration/test not evaluated.")


def predict(args):
    torch,vision = neural_imports()
    checkpoint = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    meta = checkpoint["metadata"]
    if digest_file(args.manifest) != meta["manifest_sha256"]: raise ValueError("Manifest changed after training")
    set_seed(meta["seed"],torch)
    frame = load_manifest(args.manifest)
    chosen = frame[frame.split==args.split].copy()
    args.size,args.seed = meta["size"],meta["seed"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model_factory(torch,vision,meta["use_sex"],False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    loader = loader_for(chosen,args,torch,vision,meta["mean"],meta["std"],shift=args.shift)
    chosen["prediction"] = predict_loader(model,loader,torch,device,meta["mean"],meta["std"])
    chosen["baseline_median"] = meta["baseline_median"]
    chosen["baseline_sex_median"] = [meta["baseline_sex_median"][str(int(s))] for s in chosen.male]
    chosen["manifest_sha256"],chosen["model_sha256"] = meta["manifest_sha256"],digest_file(args.checkpoint)
    chosen["shift"] = args.shift
    # Paths/patient identifiers are not needed in prediction exports.
    chosen = chosen.drop(columns=[c for c in ["path","patient_id"] if c in chosen])
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    if Path(args.out).exists(): raise ValueError("Prediction output already exists; preserve the old file")
    chosen.to_csv(args.out,index=False)
    print(f"Saved {len(chosen)} {args.split} predictions to {args.out}")


def read_predictions(path,split):
    df = pd.read_csv(path,dtype={"id":str,"group_id":str})
    validate_predictions(df,split)
    return df


def evaluate(args):
    test = read_predictions(args.predictions,"test")
    c = json.loads(Path(args.calibration).read_text())
    result = interval_columns(test,c)
    out = Path(args.out)
    if (out/"metrics.json").exists(): raise ValueError("Evaluation exists; use a new analysis directory")
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"interval_predictions.csv",index=False)
    reports = subgroup_reports(result,c["minimum_group"])
    reports.to_csv(out/"subgroups.csv",index=False)
    error = test.prediction-test.boneage
    summary = dict(n=len(test),mae_months=float(abs(error).mean()),signed_error_months=float(error.mean()),
                   alpha=c["alpha"],calibration_n=c["n"],sex_calibration_status=c["sex_q"],
                   shift=test["shift"].iloc[0],manifest_sha256=c["manifest_sha256"],model_sha256=c["model_sha256"],
                   inference_note="Bootstrap treats analysis representatives as independent; unknown repeated subjects remain a limitation.",
                   intervals=bootstrap_summary(result,args.bootstrap,args.seed,c["minimum_group"],target=1-c["alpha"]))
    summary["primary_endpoint"] = coverage_deviation_summary(result,target=1-c["alpha"],minimum_group=c["minimum_group"])
    summary["baseline_mae_months"] = {col:float(abs(test[col]-test.boneage).mean()) for col in ["baseline_median","baseline_sex_median"] if col in test}
    summary["interval_performance"] = {m:dict(coverage=float(((result.boneage>=result[f"{m}_lower"])&(result.boneage<=result[f"{m}_upper"])).mean()),mean_width_months=float((result[f"{m}_upper"]-result[f"{m}_lower"]).mean())) for m in ["global","sex"]}
    write_json(out/"metrics.json",summary)
    print(json.dumps({"n":len(test),"mae_months":summary["mae_months"],"out":str(out)}))


def calibration_sweep(args):
    cal,test = read_predictions(args.cal_predictions,"cal"),read_predictions(args.test_predictions,"test")
    if test["shift"].iloc[0] != "none": raise ValueError("Sweep requires the frozen unshifted test set")
    sizes = sorted(set(args.sizes))
    if any(n<1 for n in sizes) or args.repeats<1: raise ValueError("Positive sizes and repeats required")
    skipped = [n for n in sizes if n>len(cal)]
    rng = np.random.default_rng(args.seed)
    records=[]
    for size in sizes:
        if size>len(cal): continue
        for repeat in range(args.repeats):
            subset = cal.iloc[rng.choice(len(cal),size,replace=False)]
            c = calibrate(subset,args.alpha,args.minimum_group)
            scored = interval_columns(test,c)
            # Also reject overlap with the full calibration pool, not just subset.
            if set(test.group_id)&set(cal.group_id): raise ValueError("Calibration pool/test overlap")
            report = subgroup_reports(scored,args.minimum_group)
            report = report[report.dimension.isin(["overall","sex"])].copy()
            report["calibration_size"],report["repeat"] = size,repeat
            report["cal_sex0_n"],report["cal_sex1_n"] = c["sex_q"]["0"]["n"],c["sex_q"]["1"]["n"]
            report["cal_sex0_stable"],report["cal_sex1_stable"] = c["sex_q"]["0"]["stable_for_reporting"],c["sex_q"]["1"]["stable_for_reporting"]
            primary = coverage_deviation_summary(scored,target=1-args.alpha,minimum_group=args.minimum_group)
            for key in ["global_max_sex_coverage_deviation","sex_max_sex_coverage_deviation","max_sex_coverage_deviation_difference_sex_minus_global"]:
                report[key] = primary.get(key,np.nan)
            records.append(report)
    if not records: raise ValueError("No requested calibration size is available")
    out = Path(args.out)
    if (out/"sweep.csv").exists(): raise ValueError("Sweep output already exists")
    out.mkdir(parents=True,exist_ok=True)
    pd.concat(records,ignore_index=True).to_csv(out/"sweep.csv",index=False)
    write_json(out/"sweep_protocol.json",dict(sizes=sizes,skipped_sizes=skipped,repeats=args.repeats,seed=args.seed,
                 alpha=args.alpha,calibration_pool_n=len(cal),test_n=len(test),
                 interpretation="Prespecified calibration-size diagnostic. Repeats overlap and are not independent experiments. Never select a model or preferred calibration size from these test results."))
    print(f"Saved sweep to {out}; skipped unavailable sizes {skipped}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    a = sub.add_parser("prepare"); a.add_argument("--csv",required=True); a.add_argument("--images",required=True); a.add_argument("--out",required=True); a.add_argument("--seed",type=int,default=2026)
    a = sub.add_parser("train"); a.add_argument("--manifest",required=True); a.add_argument("--out",required=True); a.add_argument("--epochs",type=int,default=20); a.add_argument("--patience",type=int,default=5); a.add_argument("--size",type=int,default=224); a.add_argument("--batch-size",type=int,default=16); a.add_argument("--lr",type=float,default=1e-4); a.add_argument("--seed",type=int,default=2026); a.add_argument("--device"); a.add_argument("--image-only",action="store_true"); a.add_argument("--random-init",action="store_true")
    a = sub.add_parser("predict"); a.add_argument("--manifest",required=True); a.add_argument("--checkpoint",required=True); a.add_argument("--split",choices=["val","cal","test"],required=True); a.add_argument("--out",required=True); a.add_argument("--batch-size",type=int,default=16); a.add_argument("--device"); a.add_argument("--shift",choices=["none","blur","downsample"],default="none")
    a = sub.add_parser("calibrate"); a.add_argument("--predictions",required=True); a.add_argument("--out",required=True); a.add_argument("--alpha",type=float,default=.1); a.add_argument("--minimum-group",type=int,default=30)
    a = sub.add_parser("evaluate"); a.add_argument("--predictions",required=True); a.add_argument("--calibration",required=True); a.add_argument("--out",required=True); a.add_argument("--bootstrap",type=int,default=1000); a.add_argument("--seed",type=int,default=2026)
    a = sub.add_parser("calibration-sweep"); a.add_argument("--cal-predictions",required=True); a.add_argument("--test-predictions",required=True); a.add_argument("--out",required=True); a.add_argument("--sizes",type=int,nargs="+",default=[100,300,1000]); a.add_argument("--repeats",type=int,default=20); a.add_argument("--seed",type=int,default=2026); a.add_argument("--alpha",type=float,default=.1); a.add_argument("--minimum-group",type=int,default=30)
    return p


def main():
    args=build_parser().parse_args()
    if args.command=="prepare": print(json.dumps(prepare(args.csv,args.images,args.out,args.seed),indent=2))
    elif args.command=="train": train(args)
    elif args.command=="predict": predict(args)
    elif args.command=="calibrate":
        if Path(args.out).exists(): raise ValueError("Calibration artifact exists; preserve it")
        result=calibrate(read_predictions(args.predictions,"cal"),args.alpha,args.minimum_group)
        write_json(args.out,result); print(f"Saved calibration to {args.out}")
    elif args.command=="evaluate": evaluate(args)
    elif args.command=="calibration-sweep": calibration_sweep(args)


if __name__=="__main__": main()
