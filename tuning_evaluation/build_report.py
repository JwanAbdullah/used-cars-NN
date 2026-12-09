from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
h=json.loads((R/'selected_hyperparameters.json').read_text())
c=pd.read_csv(R/'model_comparison.csv')
t=pd.read_csv(R/'tuning_results.csv')
test=c[c.split=='test'].set_index('model')
nn=test.loc['Neural network']; lr=test.loc['Linear regression']
gain=100*(lr.RMSE-nn.RMSE)/lr.RMSE
hist=pd.read_csv(R/'training_history.csv')
best=hist[hist.epoch==h['best_epoch']].iloc[0]
orig=json.loads((ROOT/'inputs/original_lr_metrics.json').read_text())
delta=abs(lr.RMSE-orig['test']['RMSE'])
text=f'''Results, Evaluation, and Recommendations

Experimental design
The supplied used-car dataset contains 2,141 observations and 111 encoded input features. We retained Member 1's fixed split: 1,498 training, 321 validation and 322 test observations. All input arrays were checked for finite values and matching feature/target lengths. This is an input integrity check, not a new audit of raw-data cleaning. Numerical features were already standardized in the supplied dataset. Target prices were standardized using the training mean and standard deviation only; all reported prediction metrics were converted back to SAR.

Hyperparameter tuning
We reused Member 3's NumPy neural-network implementation with two ReLU hidden layers, a linear output, MSE loss, He initialization and Adam optimization. Nine configurations crossed hidden-layer widths (32,16), (64,32), (128,64) with learning rates 0.0001, 0.001 and 0.01. Every run used seed 42, batch size 64, a maximum of 500 epochs and early-stopping patience of 40 epochs. Validation MSE selected both the checkpoint within each run and the final configuration. Test results were computed only after this selection. No dropout or L2 penalty was added.

Selected configuration and early stopping
The selected architecture was 111 → {h['hidden_1']} → {h['hidden_2']} → 1, with learning rate {h['learning_rate']}. Its best validation epoch was {h['best_epoch']}; training ended at epoch {h['epochs_run']}. The best checkpoint was restored rather than using the last epoch. The best validation RMSE was {h['val_RMSE_SAR']:,.2f} SAR compared with {h['last_val_RMSE_SAR']:,.2f} SAR at the last epoch. At the best epoch, training MSE was {best.iloc[1]:.6f} and validation MSE was {best.iloc[2]:.6f}, both on the standardized target. Restoring the checkpoint improved validation performance relative to the last epoch; this is not a separate controlled experiment against training without early stopping.

Final evaluation
On the 322 test observations, the selected neural network achieved MAE {nn.MAE:,.2f} SAR, MSE {nn.MSE:,.2f} SAR², RMSE {nn.RMSE:,.2f} SAR and R² {nn.R2:.4f}. Ordinary least squares, fitted on the same training features with an intercept, achieved MAE {lr.MAE:,.2f} SAR, MSE {lr.MSE:,.2f} SAR², RMSE {lr.RMSE:,.2f} SAR and R² {lr.R2:.4f}. The neural network reduced test RMSE by {gain:.2f}% relative to linear regression. The linear baseline was refitted with centered NumPy least squares and an explicit rank tolerance of 1e-12 because some encoded columns are linearly dependent. Its test RMSE differs from Member 2's supplied baseline by {delta:.6f} SAR.

Interpretation of the figures
The actual-versus-predicted plot compares test predictions with the dashed identity line; deviations from that line represent prediction errors. The residual plot uses predicted minus actual price, so positive values indicate overestimation and negative values indicate underestimation. The training/validation plot shows every executed epoch, including the patience interval after the selected checkpoint. Its losses use standardized-price units and should not be confused with test MSE in SAR². The underlying values are supplied in training_history.csv.

Recommendations and limitations
For this split and search grid, the neural network provides the lower test RMSE and captures relationships that an additive linear model cannot represent. Keep linear regression as an interpretable reference. The result supports the selected configuration within this nine-run experiment; it does not establish universal superiority or statistical significance. A single seed and one validation split limit robustness. Future work should use repeated seeds or nested cross-validation, investigate large residuals and price segments, and evaluate on newer listings from an independent holdout before deployment. The supplied project already contains test evaluations, so this is a reproducible comparison on an existing holdout rather than a newly collected blind test. Preprocessing was inherited unchanged for compatibility; categorical vocabulary/grouping in the supplied preparation code uses full-data information, which should be fitted on training data only in a future strict end-to-end evaluation.

Metric definitions
For error e = predicted minus actual: MAE = mean(|e|), MSE = mean(e²), RMSE = sqrt(MSE), and R² = 1 − sum(e²)/sum((actual − mean(actual))²). Lower MAE/MSE/RMSE and higher R² indicate better predictive performance.
'''
(ROOT/'Report_Section.txt').write_text(text,encoding='utf-8')
from html import escape
paragraphs=text.strip().split('\n\n')
body='<h1>'+escape(paragraphs[0])+'</h1>'
for p in paragraphs[1:]:
    heading,content=p.split('\n',1)
    body+='<h2>'+escape(heading)+'</h2><p>'+escape(content)+'</p>'
body+='<h2>Hyperparameter search results</h2>'+t[['hidden_1','hidden_2','learning_rate','best_epoch','epochs_run','val_RMSE_SAR','last_val_RMSE_SAR']].to_html(index=False,float_format=lambda x:f'{x:,.4f}')
body+='<h2>Model comparison</h2>'+c[['model','split','MAE','MSE','RMSE','R2']].to_html(index=False,float_format=lambda x:f'{x:,.4f}')
for name in ['actual_vs_predicted.svg','residuals.svg','training_validation_loss.svg']:
    body+='<figure>'+(R/name).read_text()+'</figure>'
body+=f'<h2 dir="rtl">ملخص عربي</h2><p dir="rtl">تم اختبار ٩ إعدادات. أفضل شبكة تتكون من طبقتين مخفيتين بحجم {h["hidden_1"]} و{h["hidden_2"]}، ومعدل تعلم {h["learning_rate"]}. حققت الشبكة RMSE قدره {nn.RMSE:,.2f} ريال مقابل {lr.RMSE:,.2f} ريال للانحدار الخطي، بتحسن {gain:.2f}%. اختيرت الإعدادات باستخدام مجموعة التحقق، ثم حُسبت نتائج الاختبار. النتائج تخص تقسيمًا واحدًا وبذرة عشوائية واحدة.</p>'
(ROOT/'Member4_Report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Member 4 — Results and Evaluation</title><style>body{font:16px/1.65 Arial;color:#19324a;max-width:1050px;margin:45px auto;padding:0 25px}h1{font-size:34px}h2{margin-top:30px;color:#127b91}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border-bottom:1px solid #dbe3e9;text-align:right}th{background:#eef5f7}svg{max-width:100%;height:auto}figure{margin:30px 0;break-inside:avoid}@media print{body{margin:0}h2{break-after:avoid}}</style>'+body+'</html>',encoding='utf-8')
(ROOT/'README.txt').write_text('Member 4 — Tuning and Evaluation\n\nOpen Member4_Report.html for the complete report, tables and graphs.\nReport_Section.txt contains copy-ready report prose.\nresults/ contains all nine trials, histories, predictions, metrics, SVG figures and fitted weights.\n\nReproduce with Python 3 and numpy/pandas installed:\n  python run_evaluation.py\n  python build_report.py\n\nInputs/dataset.npz and member3_network.py were copied from the supplied ZIP. The source model is reused without changing its math. run_evaluation.py skips its original main function and plotting import. No network access is required to run the scripts. The included model weights expect the exact supplied 111-feature order; they are not a complete raw-listing preprocessing pipeline.\n',encoding='utf-8')
print(test.to_string())
print('Report complete; baseline RMSE difference:',delta)
