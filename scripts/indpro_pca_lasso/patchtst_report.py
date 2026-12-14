"""Create a self-contained, offline report from verified PatchTST results."""
from base64 import b64encode
from html import escape
import pandas as pd

from patchtst_design import OUT

STYLE = """
* {box-sizing:border-box} body {background:#f5f7fa;color:#142638;margin:0;font:16px/1.55 system-ui,sans-serif}
main {max-width:1050px;padding:3rem 4.5%;margin:auto;background:#fff}
header {border-top:5px solid #15695d;padding-top:1.3rem}
h1 {font-size:clamp(1.85rem,4vw,2.7rem);letter-spacing:-.04em;line-height:1.14;max-width:860px;margin:.6em 0}
h2 {font-size:1.45rem;letter-spacing:-.025em;margin:2.6rem 0 .5rem;border-top:1px solid #ccd8df;padding-top:1.4rem}
h3 {font-size:1.05rem;margin:1.6rem 0 .25rem}
p {max-width:81ch;margin:.7rem 0} .lead {font-size:1.15rem}
small, .note {font-size:.875rem;color:#4c5f71}
.kicker {color:#176c5c;letter-spacing:.1em;text-transform:uppercase;font-size:.8rem;font-weight:750}
table {font-size:.9rem;font-variant-numeric:tabular-nums;border-collapse:collapse;min-width:100%;white-space:nowrap}
.box {overflow-x:auto;margin:1rem 0}
th,td {padding:.55rem .65rem;border-bottom:1px solid #e0e6eb;text-align:right}
th {background:#1e364b;color:white;font-size:.83rem}
td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f1f5f7}
img {display:block;width:100%;height:auto;margin:1.2rem 0}
aside {margin-top:1.1rem;padding:.75rem 1.2rem;background:#ecf6f4;border-left:4px solid #176c5c}
summary {cursor:pointer;color:#176c5c;font-weight:650}
@media print {body {background:white;font-size:10pt}main {padding:0}td,th {font-size:8pt;padding:.28rem .32rem}h2,h3 {break-after:avoid}img,tr,aside {break-inside:avoid} .box {overflow:visible}}
"""

def table(head, rows):
    def line(tag, cells):
        return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in cells)+"</tr>"
    return '<div class="box"><table><thead>'+line("th",head)+"</thead><tbody>"+ \
           "".join(line("td",row) for row in rows)+"</tbody></table></div>"

def chart(split):
    image = b64encode((OUT/f"redundancy_vs_{split}_error.png").read_bytes()).decode("ascii")
    return f'<img alt="Training redundancy and {split} MSE and MAE across five seeds" src="data:image/png;base64,{image}">'

def render():
    def read(name):
        return pd.read_csv(OUT/f"{name}.csv")
    f = read("means").set_index(["split","condition"])
    pools = read("pool_stats")
    ct = read("contrasts").set_index(["contrast","split","metric"])
    tests = read("date_sensitivity").set_index(["contrast","split","metric"])
    stats = read("balance").set_index("condition")
    tri = read("triple_balance").set_index("condition")
    triples = read("complete_triples").set_index(["split","condition"])
    roll = read("latest_growth").set_index(["split","horizon"])
    h = read("horizons").set_index(["split","condition","horizon"])
    ab = read("differences")
    paired = ab[(ab.contrast=="higher_minus_target_like")&(ab.split=="test")]
    pairs = paired.pair.nunique()
    n = len(paired)
    nt = int(f.loc[("test","lower"),"fits"]//5)
    assert n==pairs*5 and len(pools)==45+2*n+nt*5
    names = {"unrestricted":"Original PCA + LASSO","random":"Random","target_only":"INDPRO only",
             "zero":"Zero growth","lower":"Lower","target_like":"Target-like","higher":"Higher"}
    order = ["unrestricted",*[f"cap_{k}" for k in range(90,39,-10)],"random","target_only","zero"]
    def name(k):
        return names[k] if k in names else "Cap 0."+k[-2:]
    def value(k,metric,split="test"):
        return f.loc[(split,k),metric]
    def delta(first,second,metric,split="test"):
        return 100*(value(first,metric,split)/value(second,metric,split)-1)
    def captable(split):
        rows = []
        for key in order:
            row=f.loc[(split,key)]
            if key not in ("zero","target_only"):
                b=stats.loc[key]
                extra=[f"{b.redundancy:.3f}",f"{b.mean_acf1:.3f}",f"{b.common:.4f}"]
            else:
                extra=["—"]*3
            rows.append([name(key),*extra,f"{row.mse:.9f}",f"{row.mae:.7f}",f"{row.sensitivity_h1:.3f}"])
        return table(["Training pool","Mean |r|","Lag 1","Common","MSE","MAE","1-mo response"],rows)
    def matchtable(split):
        rows = []
        for k in ["target_like","higher"]:
            b = stats.loc[k]
            m = f.loc[(split,k)]
            rows.append([name(k),int(m.fits),f"{b.mean_acf1:.3f}",f"{b.redundancy:.4f}",f"{b.common:.5f}",
                         f"{m.mse:.9f}",f"{m.mae:.7f}",f"{m.sensitivity_h1:.3f}"])
        return table(["Pool","Fits","Lag 1","Mean |r|","Common","MSE","MAE","1-mo response"],rows)
    def triple_table():
        rows = []
        for k in ["lower","target_like","higher"]:
            b = tri.loc[k]
            v,t = (triples.loc[(s,k)] for s in ["validation","test"])
            rows.append([name(k),f"{b.mean_acf1:.3f}",f"{b.redundancy:.4f}",f"{b.common:.5f}",
                         f"{v.mse:.9f}",f"{v.mae:.7f}",f"{t.mse:.9f}",f"{t.mae:.7f}"])
        return table(["Pool","Lag 1","Mean |r|","Common","Val. MSE","Val. MAE","Test MSE","Test MAE"],rows)
    def wins():
        rows=[]
        for split in ["validation","test"]:
            for metric in ["mse","mae"]:
                r=ct.loc[("higher_minus_target_like",split,metric)]
                rows.append([split.title()+" "+metric.upper(),f"{r.percent:+.2f}%",
                             f"{int(r.fits_per_group-r.first_smaller-r.ties)} / {n}",
                             f"{int((paired_subset(split).groupby('pair')[metric].mean()>0).sum())} / {pairs}",
                             f"{int((paired_subset(split).groupby('seed')[metric].mean()>0).sum())} / 5"])
        return table(["Measure","Higher vs target-like","Pair × seed","Pool averages","Seed averages"],rows)
    def paired_subset(split):
        return ab[(ab.contrast=="higher_minus_target_like")&(ab.split==split)]
    def by_horizon():
        rows=[]
        for k in ["unrestricted","random","cap_50","cap_40","target_like","higher","zero"]:
            cells=[name(k)]
            for i in range(1,4):
                r=h.loc[("test",k,i)]
                cells.extend([f"{r.mse:.9f}",f"{r.mae:.6f}"])
            rows.append(cells)
        return table(["Pool","1-mo MSE","1-mo MAE","2-mo MSE","2-mo MAE","3-mo MSE","3-mo MAE"],rows)
    def sensitivity():
        rows=[]
        for c in ["unrestricted_minus_random","cap_50_minus_random","cap_40_minus_random",
                  "higher_minus_target_like","lower_minus_target_like","random_minus_zero"]:
            r=tests.loc[(c,"test","mse")]
            a,b = c.split("_minus_")
            rows.append([name(a)+" − "+name(b),f"{1e6*r['mean']:+.3f}",f"{int(r.first_smaller_origins)} / 34",
                         f"{1e6*r.omit_three_min:+.3f} to {1e6*r.omit_three_max:+.3f}",
                         f"{1e6*r.resample_q025:+.3f} to {1e6*r.resample_q975:+.3f}"])
        return table(["Test contrast","Δ MSE","First wins","Drop 3 origins","Block resampling"],rows)
    m=ct.loc[("higher_minus_target_like","test","mse")]
    one=ct.loc[("higher_minus_target_like","test","sensitivity_h1")]
    power=value("unrestricted","power")-value("random","power")
    gap=value("unrestricted","mse")-value("random","mse")
    joint=((paired.mse>0)&(paired.sensitivity_h1>0)).sum()
    screener=read("replication").relative_change.abs().max()
    drift=read("interface_check").relative_difference.abs().max()
    assert drift<2e-6

    content = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PatchTST and INDPRO | Auxiliary selection</title><style>{STYLE}</style></head>
<body><main><header><div class="kicker">VIP research &nbsp; / &nbsp; INDPRO &nbsp; / &nbsp; September 2026 FRED-MD vintage</div>
<h1>Why random selection beat PCA + LASSO</h1>
<p class="lead">PatchTST trained on the original selection reacted more strongly to the latest month of industrial production growth. On the evaluation dates, the next month often moved the other way. Selecting less correlated auxiliaries closed most of the gap to random selection.</p></header>
<aside><b>What the matched experiment adds</b>
<p>With the two LASSO picks fixed and the common scores and redundancy closely matched, the higher-persistence pools increased test MSE by {m.percent:.2f}% on average. The effect is smaller than the original {delta('unrestricted','random','mse'):.2f}% gap to random. The two comparisons involve different pools, so their ratio cannot tell us how much of the original gap persistence caused.</p></aside>
<p class="note">{len(pools)} distinct training runs, five seeds and a zero-growth forecast. The same 34 rolling origins are shared across conditions in each evaluation period. The test dates had been examined before this investigation. All comparisons are exploratory.</p>
<h2>01 &nbsp; Correlation caps</h2>
<p>The original set contains 13 common-factor picks and two with nonzero LASSO scores. A cap limits the absolute correlation of any pair of series in a pool. Mean |r| averages the 105 absolute pairwise correlations. Lag 1 averages the signed one-month autocorrelations. Common is the average common-factor relevance score from training.</p>
<h3>Validation · January 2020 through December 2022</h3>{captable('validation')}
{chart('validation')}
<h3>Test · January 2023 through December 2025</h3>{captable('test')}
<p><b>The 0.50 cap kept both LASSO picks.</b> It cut test MSE by {-delta('cap_50','unrestricted','mse'):.2f}% against the original and finished {abs(delta('cap_50','random','mse')):.2f}% below random. The 0.40 cap had the lowest neural test MSE in the sweep. It excludes BAA because its correlation with S&amp;P dividend yield is 0.440. Its validation MSE was within {abs(delta('cap_40','random','mse')):.3f}% of random.</p>
{chart('test')}
<p><b>Zero growth had smaller errors.</b> On these dates even the 0.40 cap had {delta('cap_40','zero','mse'):.1f}% higher test MSE than forecasting zero. The INDPRO-only model uses the full 500 updates on the target, giving it 2.5 times the target exposure of every auxiliary run.</p>
<h2>02 &nbsp; Holding redundancy and relevance close</h2>
<p>All matched pools include BAA and S&amp;P dividend yield plus 13 of the same 40 eligible common-factor candidates. The pair limits are 0.005 for mean |r|, 0.001 for the common score and 0.01 for the mean absolute difference between sorted common scores of those 13 picks. These are proxies for economic relevance. Individual indicators and sectors can still differ.</p>
<p>We used the first {pairs} of 100 saved pair IDs in their existing order. IDs came from training-only matching. Forecast losses played no role in choosing pairs. The averages below include all {pairs} pairs, each run with five seeds.</p>
<h3>Validation</h3>{matchtable('validation')}
<h3>Test</h3>{matchtable('test')}
<h3>How often did the target-like pool win?</h3>
<p>Percentages show the extra error of the higher-persistence pool relative to the target-like pool. Wins count lower errors for the target-like pool. The last two columns average over seeds and pairs respectively.</p>
{wins()}
<h3>Lower persistence as a third comparison</h3>
<p>We drew 800,000 candidate pools with extra weight on lower autocorrelation. We required mean lag 1 between 0.12 and 0.20 and the same tolerances against both members. The search found distinct third pools for 75 of the 100 saved pairs, including {nt} of the {pairs} run here. The table below compares only these {nt} complete triples ({nt*5} fits per group). A missing match does not establish that a match is impossible.</p>
{triple_table()}
<h2>03 &nbsp; Why the latest month matters</h2>
<p>Across the 454 training windows, the correlation between the most recent growth rate and next month's realized growth was {roll.loc[('training',1),'correlation']:+.3f}. It was {roll.loc[('validation',1),'correlation']:+.3f} in validation and {roll.loc[('test',1),'correlation']:+.3f} in the 34 test windows. The sign of monthly growth reversed in {int(round((1-roll.loc[('test',1),'same_sign'])*34))} of those 34 test cases. These figures use only windows for which all three forecast months fit in the period. Across all 480 training months, INDPRO's lag-one autocorrelation was +0.280.</p>
<p>The <b>1-mo response</b> measures how much the next forecast changes for a small change in the last observed growth rate, with the other 23 months held fixed. We perturb the last observation by ±0.01 training standard deviations and average the central difference slope across origins and runs. This is a local model response, distinct from the observed correlation.</p>
<p>On test dates the response averaged {value('unrestricted','sensitivity_h1'):.3f} for the original selector and {value('random','sensitivity_h1'):.3f} for random. In the matched comparison, the higher-persistence pool increased that response by {one.percent:.1f}% and produced both a larger response and higher MSE in {joint} of {n} pair-and-seed comparisons.</p>
<p>Measured from zero, forecasts had an average root mean square magnitude of {value('unrestricted','forecast_rms'):.6f} with the original selector and {value('random','forecast_rms'):.6f} with random. Using MSE = mean(y²) + mean(f²) − 2 mean(yf), the original selector’s larger mean squared forecast accounts arithmetically for {100*power/gap:.1f}% of its test MSE gap to random. The rest comes from a less favorable cross-product with observed growth. This identity describes the errors and makes no causal attribution.</p>
<h3>Test errors by month ahead</h3>{by_horizon()}
<h2>04 &nbsp; How much do the dates matter?</h2>
<p>Each row is the first method minus the second in <b>millionths of MSE</b>. Negative differences favor the first method. For each origin we average losses over all three horizons and matched fits. The middle range drops each possible consecutive set of three origins in turn. The final range uses the middle 95% of 10,000 circular resamples of six-origin blocks, with the same date indices for both methods.</p>
{sensitivity()}
<p class="note">The ranges describe sensitivity to this particular sample. They are not formal confidence intervals. The forecasts overlap, the matched pools reuse many indicators and all dates come from one revised vintage. Five seeds cannot establish how the models will fare in other economic regimes.</p>
<h2>05 &nbsp; Reproduction and next experiment</h2>
<p>PatchTST trained on January 1980 through December 2019 with univariate 24-month histories, three monthly forecasts per history, batches of 32 and one CPU thread per fit. The shared model learned to forecast each training series from its own history. INDPRO forecasts use INDPRO history alone. Within each seed we shared the initialization, order of updates, target examples and auxiliary dates. Each of 15 auxiliaries contributed 640 examples. Each mixed run used 200 target updates and 300 auxiliary updates.</p>
<p>We verified the data checksum, training scaling and 500 optimizer steps. Two separate seed-zero reruns with the original comparison function reproduced the same sample dates, series assignments and error metrics. The largest relative deviation of the fresh controls from the earlier archive across five seeds was {100*screener:.3f}%. All tables use fresh fits, giving each of 34 origins equal weight and then averaging losses over fits. MSE uses squared monthly log growth. MAE uses monthly log growth.</p>
<aside><b>Next decision</b><p>Keep the 0.50 cap as a candidate that preserves both LASSO picks. Compare it against a persistence restriction, the original selector, random pools and zero growth at several earlier rolling cutoffs. Refit selection and scaling at each cutoff and choose the protocol before examining new errors.</p></aside>
</main></body></html>"""
    path=OUT/"INDPRO_PatchTST.html"
    path.write_text(content,encoding="utf-8")
    print(path, len(content), "bytes")

if __name__=="__main__":
    render()
