"""Run Member 4 experiments. Requires Python 3, numpy and pandas only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
# Reuse Member 3's exact model and Adam implementation without plotting imports.
source = (ROOT / 'member3_network.py').read_text().split('def main():')[0]
source = source.replace('import matplotlib.pyplot as plt', '')
scope = {'__file__': str(ROOT / 'member3_network.py')}
exec(compile(source, 'member3_network.py', 'exec'), scope)
Net, Adam, metrics = (scope[k] for k in ('NeuralNetwork','Adam','metrics'))
d = np.load(ROOT / 'inputs/dataset.npz', allow_pickle=False)
X = {s:d['X_'+s].astype(float) for s in ('train','val','test')}
y = {s:d['y_'+s].astype(float).ravel() for s in X}
for s in X:
    assert X[s].shape[0] == len(y[s]) and np.isfinite(X[s]).all() and np.isfinite(y[s]).all()
mean, std = y['train'].mean(), y['train'].std()
ys = {s:((y[s]-mean)/std).reshape(-1,1) for s in ('train','val')}
names = ('W1','b1','W2','b2','W3','b3')
rows, winner = [], None
for h1,h2 in [(32,16),(64,32),(128,64)]:
    for rate in [0.0001,0.001,0.01]:
        model = Net(X['train'].shape[1],h1,h2)
        opt = Adam(model); opt.learning_rate = rate
        rng = np.random.default_rng(42)
        best, stale, history = float('inf'), 0, []
        for epoch in range(1,501):
            indices = rng.permutation(len(y['train']))
            for start in range(0,len(indices),64):
                ix = indices[start:start+64]
                model.forward(X['train'][ix])
                opt.update(model, model.backward(X['train'][ix],ys['train'][ix]))
            tr = np.mean((model.predict(X['train'])-ys['train'].ravel())**2)
            va = np.mean((model.predict(X['val'])-ys['val'].ravel())**2)
            history.append([epoch,tr,va])
            assert np.isfinite(tr+va)
            if va < best:
                best, best_epoch, stale = va,epoch,0
                weights = {k:getattr(model,k).copy() for k in names}
            else: stale += 1
            if stale >= 40: break
        run = f'{h1}_{h2}_lr{rate}'
        hist = pd.DataFrame(history,columns=['epoch','train_MSE_standardized','validation_MSE_standardized'])
        hist.to_csv(OUT / (run+'_history.csv'),index=False)
        row = dict(run=run,hidden_1=h1,hidden_2=h2,learning_rate=rate,best_epoch=best_epoch,epochs_run=epoch,
                   best_val_MSE_standardized=best,val_RMSE_SAR=float(np.sqrt(best)*std),
                   last_val_RMSE_SAR=float(np.sqrt(va)*std),stopped_early=epoch<500)
        rows.append(row)
        print(json.dumps(row),flush=True)
        if winner is None or best < winner['best_val_MSE_standardized']:
            winner = row.copy(); winning_weights = weights; winning_hist = hist.copy()
table = pd.DataFrame(rows).sort_values('val_RMSE_SAR')
table.to_csv(OUT/'tuning_results.csv',index=False)
for k,v in winning_weights.items(): setattr(model,k,v)
feature_names = np.array(json.loads((ROOT/'inputs/preprocessing_meta.json').read_text())['feature_names'], dtype=str)
np.savez(OUT/'selected_model.npz',**winning_weights,y_mean=mean,y_std=std,feature_names=feature_names)
winning_hist.to_csv(OUT/'training_history.csv',index=False)
# Centered ordinary least squares, with an explicit stable rank tolerance.
xmean = X['train'].mean(axis=0)
coef = np.linalg.lstsq(X['train']-xmean,y['train']-mean,rcond=1e-12)[0]
intercept = mean-xmean@coef
np.savez(OUT/'linear_model.npz',coef=coef,intercept=intercept)
comparison=[]
preds={}
for s in X:
    preds[s] = {'Neural network':model.predict(X[s])*std+mean,'Linear regression':X[s]@coef+intercept}
    frame = pd.DataFrame({'actual_SAR':y[s]})
    for label,p in preds[s].items():
        comparison.append(dict(model=label,split=s,**metrics(y[s],p)))
        frame[label+'_predicted_SAR']=p
        frame[label+'_error_SAR']=p-y[s]
    frame.to_csv(OUT/(s+'_predictions.csv'),index=False)
comp = pd.DataFrame(comparison)
comp.to_csv(OUT/'model_comparison.csv',index=False)
winner.update(seed=42,batch_size=64,max_epochs=500,patience=40,optimizer='Adam',target_mean=float(mean),target_std=float(std),input_features=X['train'].shape[1],regularization='Early stopping; no dropout or L2')
(OUT/'selected_hyperparameters.json').write_text(json.dumps(winner,indent=2))
(OUT/'metrics.json').write_text(json.dumps(comparison,indent=2))

def plot(filename,title,xlabel,ylabel,series,line=False,diagonal=False,zero=False):
    from html import escape
    w,h=900,520; left,right,top,bottom=95,30,55,75
    xx=np.concatenate([np.asarray(s[1]) for s in series]); yy=np.concatenate([np.asarray(s[2]) for s in series])
    xmin,xmax=float(xx.min()),float(xx.max()); ymin,ymax=float(yy.min()),float(yy.max())
    if diagonal: xmin=ymin=min(xmin,ymin); xmax=ymax=max(xmax,ymax)
    if zero: ymin=min(0,ymin); ymax=max(0,ymax)
    pad=(ymax-ymin)*.06 or 1; ymin-=pad; ymax+=pad
    sx=lambda v:left+(v-xmin)/(xmax-xmin or 1)*(w-left-right)
    sy=lambda v:h-bottom-(v-ymin)/(ymax-ymin)*(h-top-bottom)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520"><rect width="900" height="520" fill="white"/><g font-family="Arial" font-size="13" fill="#183047">',f'<text x="450" y="27" text-anchor="middle" font-size="20">{escape(title)}</text>']
    for i in range(6):
        xv=xmin+(xmax-xmin)*i/5; yv=ymin+(ymax-ymin)*i/5
        parts += [f'<path d="M {left} {sy(yv)} H {w-right}" stroke="#e4e9ef"/>',f'<text x="{left-10}" y="{sy(yv)+4}" text-anchor="end">{yv:,.2f}</text>',f'<text x="{sx(xv)}" y="{h-bottom+23}" text-anchor="middle">{xv:,.0f}</text>']
    if diagonal: parts.append(f'<path d="M {sx(xmin)} {sy(xmin)} L {sx(xmax)} {sy(xmax)}" stroke="#555" stroke-dasharray="6 4"/>')
    if zero: parts.append(f'<path d="M {left} {sy(0)} H {w-right}" stroke="#555"/>')
    for j,(label,xs,ys_,color) in enumerate(series):
        if line:
            pts=' '.join(f'{sx(a):.2f},{sy(b):.2f}' for a,b in zip(xs,ys_))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        else:
            parts.extend(f'<circle cx="{sx(a):.2f}" cy="{sy(b):.2f}" r="3" fill="{color}" opacity=".55"/>' for a,b in zip(xs,ys_))
        parts.append(f'<text x="{left+15+j*300}" y="{top+15}" fill="{color}">{escape(label)}</text>')
    parts.extend([f'<text x="450" y="505" text-anchor="middle">{escape(xlabel)}</text>',f'<text transform="translate(20,260) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>','</g></svg>'])
    (OUT/filename).write_text(''.join(parts),encoding='utf-8')
p=preds['test']['Neural network']
plot('actual_vs_predicted.svg','Selected neural network: test predictions','Actual price (thousand SAR)','Predicted price (thousand SAR)',[('Neural network',y['test']/1000,p/1000,'#167d99')],diagonal=True)
plot('residuals.svg','Selected neural network: test errors','Predicted price (thousand SAR)','Predicted minus actual (thousand SAR)',[('Error; positive = overestimate',p/1000,(p-y['test'])/1000,'#167d99')],zero=True)
plot('training_validation_loss.svg','Selected network: training and validation loss','Epoch','MSE on standardized target',[('Training',winning_hist.iloc[:,0],winning_hist.iloc[:,1],'#167d99'),('Validation',winning_hist.iloc[:,0],winning_hist.iloc[:,2],'#d56a31')],line=True)
manifest={'dataset_sha256':hashlib.sha256((ROOT/'inputs/dataset.npz').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'split_sizes':{s:len(y[s]) for s in X},'finite_inputs':True}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
print('FINISHED',json.dumps(winner),flush=True)
