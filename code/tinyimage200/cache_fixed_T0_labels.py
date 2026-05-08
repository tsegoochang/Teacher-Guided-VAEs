#!/usr/bin/env python
import argparse,inspect,json,pickle,sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"/"tinyimagenet200"))
import tinyimagenet200_resume_pipeline as pipe
_main=sys.modules["__main__"]
for n,o in inspect.getmembers(pipe):
    if inspect.isclass(o):
        setattr(_main,n,o)
@torch.no_grad()
def cache_split(args,split,out_name):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=pipe.TinyImageNetDataset(args.tiny_root,split=split)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=False,drop_last=False)
    teacher=pickle.load(open(Path(args.teacher_dir)/"teacher_gmm.pkl","rb"))
    state=torch.load(Path(args.teacher_dir)/"base_after_search.pt",map_location="cpu")
    model=pipe.ConvVAE64(latent_dim=args.latent_dim,base_channels=args.base_channels,teacher_k=args.teacher_k).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    probs_all=[]; hard_all=[]
    for batch in loader:
        x=batch[0] if isinstance(batch,(tuple,list)) else batch
        x=x.to(device)
        dummy=torch.full((x.size(0),args.teacher_k),1.0/float(args.teacher_k),device=device)
        out=model(x,dummy)
        mu=out[1] if isinstance(out,(tuple,list)) else out["mu"]
        probs=teacher.probs_from_mu(mu.detach().cpu().numpy()).astype("float32")
        probs_all.append(probs)
        hard_all.append(np.argmax(probs,axis=1).astype("int64"))
    probs=np.concatenate(probs_all)
    hard=np.concatenate(hard_all)
    np.save(Path(args.teacher_dir)/out_name,probs)
    np.save(Path(args.teacher_dir)/out_name.replace(".npy","_hard.npy"),hard)
    usage=np.bincount(hard,minlength=args.teacher_k).astype(float)
    usage/=usage.sum()
    ent=-np.sum(usage[usage>0]*np.log(usage[usage>0]))
    report={"split":split,"n":len(ds),"k":args.teacher_k,"file":out_name,
            "hard_file":out_name.replace(".npy","_hard.npy"),
            "hard_entropy":float(ent),"hard_entropy_norm":float(ent/np.log(args.teacher_k)),
            "min_mass":float(usage.min()),"max_mass":float(usage.max()),"nonempty":int((usage>0).sum())}
    Path(args.teacher_dir,out_name.replace(".npy","_report.json")).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tiny-root",required=True)
    ap.add_argument("--teacher-dir",required=True)
    ap.add_argument("--batch-size",type=int,default=256)
    ap.add_argument("--num-workers",type=int,default=2)
    ap.add_argument("--latent-dim",type=int,default=64)
    ap.add_argument("--base-channels",type=int,default=64)
    ap.add_argument("--teacher-k",type=int,default=200)
    a=ap.parse_args()
    cache_split(a,"train","fixed_T0_train.npy")
    cache_split(a,"val","fixed_T0_val.npy")
if __name__=="__main__":
    main()
