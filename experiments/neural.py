from pathlib import Path
import sys, copy, os, json
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from pytorch_tabnet.tab_model import TabNetClassifier

root=Path(__file__).resolve().parent
data=Path(os.environ.get("PHISHING_DATA_DIR",Path("data")))
split_file=root/"split_membership.csv"
if not split_file.is_file():
    split_file=root.parent/"results"/"split_membership.csv"
split=pd.read_csv(split_file)
device="cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(3)
class ConvLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(1,32,5,stride=2,padding=2)
        self.lstm=nn.LSTM(32,48,batch_first=True)
        self.head=nn.Linear(48,1)
    def forward(self,x):
        sequence=self.conv(x.unsqueeze(1)).relu().transpose(1,2)
        return self.head(self.lstm(sequence)[0].mean(1)).flatten()

for k,(name,s) in enumerate(split.groupby("dataset",sort=False)):
    if k==0:
        raw=pd.DataFrame(arff.loadarff(os.environ["PHISHING_UCI_ARFF"])[0]).astype(int)
        y=(raw.pop("Result")==-1).astype(int)
    elif k==1:
        raw=pd.read_csv(data/"Phishing_Legitimate_full.csv")
        y=(raw.pop("CLASS_LABEL")=="b'1'").astype(int)
    else:
        raw=pd.read_csv(data/"dataset_full.csv")
        y=raw.pop("phishing")
    assert np.array_equal(y.iloc[s.row],s.phishing)
    parts={key:g.row.to_numpy() for key,g in s.groupby("split")}
    tr,va,ca,te=[parts[key] for key in ("train","selection","calibration","test")]
    raw=raw.loc[:,raw.iloc[tr].nunique()>1]
    X=StandardScaler().fit(raw.iloc[tr]).transform(raw).astype("float32")
    y=y.to_numpy()
    out=s[s.split=="test"][["dataset","row","group","phishing"]].copy()
    fits=[]
    for model in ("CNN-LSTM","TabNet"):
        torch.manual_seed(347)
        if model=="TabNet":
            net=TabNetClassifier(n_d=16,n_a=16,n_steps=3,seed=347,verbose=0,device_name=device,optimizer_params={"lr":0.01})
            net.fit(X[tr],y[tr],eval_set=[(X[va],y[va])],eval_metric=["logloss"],max_epochs=50,patience=8,batch_size=1024,virtual_batch_size=256,num_workers=0)
            prob=lambda idx:net.predict_proba(X[idx])[:,1]
            epoch=net.best_epoch+1
        else:
            xx=torch.tensor(X,device=device)
            yy=torch.tensor(y,dtype=torch.float32,device=device)
            net=ConvLSTM().to(device)
            optimizer=torch.optim.Adam(net.parameters(),lr=.002)
            loss=nn.BCEWithLogitsLoss()
            best=np.inf
            for e in range(50):
                net.train()
                for ids in np.array_split(np.random.default_rng(347+e).permutation(tr),int(np.ceil(len(tr)/512))):
                    optimizer.zero_grad()
                    loss(net(xx[ids]),yy[ids]).backward()
                    optimizer.step()
                net.eval()
                with torch.no_grad():
                    val=loss(net(xx[va]),yy[va]).item()
                if val<best:
                    best,epoch,state=val,e+1,copy.deepcopy(net.state_dict())
                if e+1-epoch>=8: break
            net.load_state_dict(state)
            @torch.no_grad()
            def prob(idx):
                return np.concatenate([net(xx[i]).sigmoid().cpu().numpy() for i in np.array_split(idx,int(np.ceil(len(idx)/1024)))])
        p=prob(ca)
        threshold=max(sorted(np.arange(20,81)/100,key=lambda t:(round(abs(t-.5),4),t)),key=lambda t:np.mean((p>=t)==y[ca]))
        p=prob(te)
        out["p_"+model]=p
        out["pred_"+model]=(p>=threshold).astype(int)
        fits.append(dict(model=model,epoch=int(epoch),threshold=float(threshold)))
        print(ascii(name),model,epoch,threshold,flush=True)
    out.to_csv(root/f"neural-{k}.csv",index=False,float_format="%.17g")
    (root/f"fit-{k}.json").write_text(json.dumps(fits))

