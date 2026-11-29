"""Build reports/report.html (self-contained) from the outputs of run_analysis.py."""
import base64
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).parent / "reports"


def figure(name, caption):
    data = base64.b64encode((R / "figures" / f"{name}.png").read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def table(name):
    frame = pd.read_csv(R / "tables" / f"{name}.csv")
    return f'<div class="wrap">{frame.to_html(index=False, border=0, float_format="%.3f", na_rep="-")}</div>'


def build():
    f = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    final, rate = f["final"], f["rate_Class"]
    travel = f["rate_Type of Travel"]
    parts = [
        "<h1>Airline Passenger Satisfaction: data mining report</h1>",
        f"<h2>Summary</h2><ul><li>The tuned {f['best_model']} model reaches <b>F1 {final['F1']:.3f}</b>, "
        f"accuracy {final['Accuracy']:.3f} and ROC AUC {final['ROC AUC']:.3f} on the unseen test file.</li>"
        "<li>Type of travel, inflight wifi and customer type matter most to the model.</li>"
        f"<li>Satisfaction is {rate['Business']}% in Business class against {rate['Eco']}% in Eco.</li>"
        "<li>The ratings do not form clearly separated clusters.</li></ul>",
        "<h2>1. Data collection</h2>",
        f"<p>{f['train_rows']:,} training and {f['test_rows']:,} test passengers, {f['columns']} columns. "
        f"The target is <i>satisfaction</i>; {f['positive_share']:.1%} of training passengers are satisfied. "
        "Ratings are on a 1 to 5 scale, with 0 for not applicable.</p>",
        "<h2>2. Cleaning</h2><ul>" + "".join(f"<li>{x}</li>" for x in f["cleaning"]) + "</ul>",
        f"<p>Arrival delay is missing in {f['missing_arrival']} training rows. It is imputed with the training "
        "median inside the pipeline.</p>",
        "<h2>3. Exploration</h2>", figure("target", "Classes are only mildly imbalanced"),
        figure("segments", "Satisfaction rate by segment"),
        f"<p>Business travellers are satisfied {travel['Business travel']}% of the time, personal travellers "
        f"{travel['Personal travel']}%.</p>",
        figure("ratings", "Mean ratings of the two classes"), figure("distributions", "Distributions (delay on a log scale)"),
        table("outliers"),
        "<p>Delays are strongly skewed. The extreme values are plausible flights, so they are kept.</p>",
        figure("correlation", "Spearman correlation"),
        "<h2>4. Preprocessing</h2><p>Median imputation, standardisation and one-hot encoding, all fitted on "
        "training data only. Choices compared by 5-fold cross-validation on 12,000 rows:</p>", table("preprocessing"),
        "<p>Scaling is essential for k-NN. Treating rating 0 as missing helps logistic regression. The main "
        "pipeline keeps 0 as its own level, which is a limitation for the linear models.</p>",
        "<h2>5. Classification</h2><h3>Model selection (stratified 5-fold, 12,000 training rows)</h3>",
        table("cross_validation"),
        f"<p>{f['best_model']} was selected by cross-validation and tuned by grid search: "
        f"<code>{f['best_params']}</code>.</p>",
        "<h3>Test file results</h3>", table("test_results"),
        "<p>SVM was trained on 8,000 rows and k-NN on 30,000 to limit computing time, so their scores are not "
        "directly comparable with the others.</p>", table("final_model"),
        f"<p>Training F1 of the tuned model is {f['train_f1']:.3f}, close to the test F1, so there is little sign "
        "of overfitting. Compare the tuned row with the default model above: tuning brought no real gain on the test file.</p>",
        figure("confusion", "Confusion matrix"), figure("roc", "ROC curves, four best models"),
        figure("pr", "Precision-recall curves, four best models"), figure("learning_curve", "Learning curve"),
        "<h3>Class imbalance (logistic regression, cross-validation)</h3>", table("imbalance"),
        "<p>Rebalancing trades precision for recall without improving F1.</p>",
        "<h3>Decision threshold (validation split)</h3>", table("threshold"),
        "<p>The default 0.5 gives the best F1 of the tested values. A lower value catches more satisfied "
        "passengers at the cost of precision.</p>",
        "<h3>Feature importance</h3>", figure("importance", "Permutation importance"),
        "<p>Importance shows what the model relies on. It does not prove cause. The survey ratings were collected "
        "from the same passengers as the satisfaction answer.</p>",
        "<h2>6. Clustering</h2><p>14 service ratings, standardised, 2,000 sampled passengers. The silhouette is "
        "highest at k=2; k=3 is used to obtain more detailed profiles.</p>", figure("elbow", "Choosing k"),
        table("clustering"), figure("clusters", "k-Means clusters"), table("cluster_profiles"),
        "<p>k-Means finds three profiles: good overall, poor overall, and good on board but poor on digital and "
        "booking services. Silhouette values are low, so the groups overlap. DBSCAN and OPTICS (eps=2.5, "
        "min_samples=10) do not give useful partitions; the OPTICS internal scores ignore the many noise points "
        "and must not be compared with the others.</p>",
        "<h2>7. Association rules</h2>",
        f"<p>20,000 sampled passengers, min support 0.08, min confidence 0.7, itemsets of up to 4 items: "
        f"{f['itemsets']:,} frequent itemsets and {f['rules']:,} rules. Apriori and FP-Growth agree.</p>",
        "<h3>Rules leading to satisfaction</h3>", table("rules_satisfied"),
        "<h3>Rules leading to dissatisfaction</h3>", table("rules_dissatisfied"), table("benchmark"),
        "<p>On this small set of items Apriori is as fast as or faster than FP-Growth. FP-Growth's advantage "
        "depends on the data and implementation. Timings vary between computers.</p>",
        "<h2>8. Recommendations to test</h2><ul><li>Improve inflight wifi, especially for personal travellers.</li>"
        "<li>Simplify online boarding.</li><li>Study what Eco passengers on personal trips expect.</li></ul>"
        "<p>These are associations in survey data. Confirm them with an experiment before investing.</p>",
    ]
    style = ("<meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             "<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 16px;"
             "line-height:1.55;color:#1E1B3A}h1,h2{color:#312E81}h2{border-bottom:2px solid #E0E7FF;margin-top:2em}"
             "img{max-width:100%}figure{margin:20px 0;text-align:center}.wrap{overflow-x:auto}"
             "table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ddd;padding:5px;text-align:right}</style>")
    (R / "report.html").write_text(f"<!doctype html><title>Airline satisfaction report</title>{style}{''.join(parts)}", encoding="utf-8")


if __name__ == "__main__":
    build()
    print("Wrote reports/report.html")
