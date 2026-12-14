"""Standalone report for the matched INDPRO experiment. No network assets."""
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from relevance_design import OUT, BLOCKS, SEEDS

CSS="""
* {box-sizing:border-box} body{margin:0;color:#162c42;background:#f0f3f6;
font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1060px;margin:auto;background:white;padding:3.3rem 4.5%}
header{border-top:5px solid #007562;padding-top:1.2rem}
h1{font-size:clamp(2rem,4vw,2.9rem);line-height:1.13;letter-spacing:-.04em;margin:.55em 0}
h2{border-top:1px solid #ccd5de;padding-top:1.25rem;margin:2.3rem 0 .65rem;
font-size:1.55rem;letter-spacing:-.025em;line-height:1.25}
h3{margin:1.6rem 0 .2rem;font-size:1.1rem}
p{margin:.65rem 0;max-width:84ch}.small{font-size:.88rem;color:#506174}
.tag{font-weight:720;text-transform:uppercase;letter-spacing:.11em;font-size:.81rem;color:#007562}
.lead{font-size:1.1rem}aside{background:#eaf6f2;border-left:4px solid #007562;
padding:.7rem 1.3rem;margin:1.25rem 0}
.wrap{overflow:auto;margin:1rem 0}table{font-variant-numeric:tabular-nums;white-space:nowrap;
border-collapse:collapse;width:100%;font-size:.91rem}
th,td{text-align:right;padding:.58rem .7rem;border-bottom:1px solid #e0e6ee}
td:first-child,th:first-child{text-align:left}th{color:white;background:#1d3951;font-size:.82rem}
tr:nth-child(even){background:#f3f6fa}.down{color:#006756;font-weight:670}.up{color:#9c4019;font-weight:670}
summary{font-weight:650;color:#0a5c66;cursor:pointer;padding:.5rem 0}
details{border-top:1px solid #e0e6ee;padding:.35rem 0}
figure{margin:1.4rem 0 .8rem}figcaption{color:#506174;font-size:.87rem}
svg{max-width:100%;height:auto;display:block}
@media print {main{padding:0}h2,h3{break-after:avoid}body{font-size:10pt}table{font-size:8pt}
td,th{font-size:8pt;padding:.25rem .4rem}tr,aside,figure{break-inside:avoid}.wrap{overflow:visible}}
"""
NAMES={"low":"Low common","high":"High common","middle":"Middle, both picks","no_lasso":"Middle, replacements",
       "stronger":"Stronger predictive","weaker":"Weaker predictive","zero":"Zero growth","random":"Random",
       "unrestricted":"Original PCA + LASSO","cap_40":"Cap 0.40","cap_50":"Cap 0.50","target_only":"INDPRO only"}
PAIRS={"high_minus_low":"High vs low common","middle_minus_no_lasso":"LASSO picks vs replacements",
       "stronger_minus_weaker":"Stronger vs weaker predictive"}
CORE=["low","middle","high","no_lasso","weaker","stronger"]
SPLITS=["validation","test"]


def table(head,rows):
    def line(tag,cells):
        def format_cell(v):
            c=""
            if tag=="td" and str(v).endswith("%") and str(v).startswith(("-","+")):
                c=' class="down"' if str(v).startswith("-") else ' class="up"'
            return f"<{tag}{c}>{escape(str(v))}</{tag}>"
        return "<tr>"+"".join(format_cell(v) for v in cells)+"</tr>"
    return '<div class="wrap"><table><thead>'+line("th",head)+"</thead><tbody>"+ \
        "".join(line("td",row) for row in rows)+"</tbody></table></div>"


def plot(gaps,split,means):
    """A dot per matched block on a common scale, with the pooled gap marked."""
    gaps=gaps[(gaps.split==split)&(gaps.horizon==0)]
    items=[]
    for key,label in PAIRS.items():
        g=gaps[gaps.contrast==key].sort_values("pair")
        den=means.loc[(split,key.split("_minus_")[1]),"mse"]
        items.append((label,100*g.mse.values/den))
    span=max(1,int(np.ceil(max(np.max(abs(v)) for _,v in items))))
    scale=280/span
    def x(v):return 560+v*scale
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 895 263" role="img" aria-label="{split.title()} MSE differences for 20 matched blocks">',
         '<rect width="895" height="263" fill="#f7f9fc" rx="10"/>',
         '<g font-family="system-ui,sans-serif" font-size="14" fill="#203a52">']
    for v in np.linspace(-span,span,5):
        color="#526476" if v==0 else "#dce4eb"
        svg.append(f'<line x1="{x(v)}" x2="{x(v)}" y1="22" y2="217" stroke="{color}"/>')
        svg.append(f'<text x="{x(v)}" y="241" text-anchor="middle">{v:g}%</text>')
    for k,(name,values) in enumerate(items):
        y=52+66*k
        svg.append(f'<text x="17" y="{y+5}" font-weight="600">{escape(name)}</text>')
        svg.append(f'<path d="M280 {y} H840" stroke="#dce4eb"/>')
        for j,v in enumerate(values):
            shade="#007662" if v<0 else "#b15524"
            cy=y+((j*3)%7-3)*4.7
            svg.append(f'<circle cx="{x(v):.2f}" cy="{cy}" r="4" fill="{shade}" opacity=".73"><title>Block {j+1}, {v:+.2f}%</title></circle>')
        center=x(np.mean(values))
        svg.append(f'<line x1="{center:.2f}" x2="{center:.2f}" y1="{y-22}" y2="{y+22}" stroke="#102d46" stroke-width="3"/>')
    svg.append("</g></svg>")
    return '<figure>'+''.join(svg)+'<figcaption>Each dot is one matched set averaged across seeds. Its MSE gap is divided by the overall mean MSE of the second group. Left of zero favors the first group. A dark bar marks the average. Hover for the set ID.</figcaption></figure>'


def render():
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    d=json.loads((OUT/"target_design.json").read_text())
    m=read("means").set_index(["split","condition"])
    gaps=read("gaps_by_pair")
    ct=read("contrasts").set_index(["contrast","split","horizon","metric"])
    bal=read("balance").set_index("condition")
    rob=read("robustness").set_index(["contrast","split","metric"])
    history=read("historical_factors")
    direct=read("direct_means").set_index(["condition","split"])
    cand=read("candidate_relevance")
    indicators=read("direct_indicators").set_index(["series","split","horizon"])
    exclusion=read("validation_exclusions").set_index(["contrast","excluded","metric"])
    trail=read("fit_audit")
    assert len(trail[trail.pair>0])==BLOCKS*5*len(SEEDS) and len(m)==24
    assert history.rank_identical.all()
    def comp(k,s,measure="mse",h=0):
        return ct.loc[(k,s,h,measure)]
    def pc(x):
        return "0.00%" if abs(x)<.005 else f"{x:+.2f}%"
    def compare_table(split,h=0):
        rows=[]
        for key,name in PAIRS.items():
            r=comp(key,split,"mse",h)
            q=comp(key,split,"mae",h)
            rows.append([name,pc(r.percent),pc(q.percent),f"{int(r.first_lower)}/100",
                         f"{int(q.first_lower)}/100",f"{int(r.blocks_lower)}/20"])
        return table(["Comparison","Δ MSE","Δ MAE","MSE wins","MAE wins","Sets won, MSE"],rows)
    def units(names):
        return table(["Pool","Val. MSE","Val. MAE","Test MSE","Test MAE"],
            [[NAMES[k],f"{m.loc[('validation',k),'mse']:.9f}",f"{m.loc[('validation',k),'mae']:.7f}",
              f"{m.loc[('test',k),'mse']:.9f}",f"{m.loc[('test',k),'mae']:.7f}"] for k in names])
    def matching():
        return table(["Pool","PCA score","Lag 1","Lag 2","Lag 3","Mean |r|","Predictive rank"],
            [[NAMES[k],*[f"{bal.loc[k,name]:.5f}" for name in ("common","lag1","lag2","lag3","redundancy")],
             f"{100*bal.loc[k,'gain_rank']:.1f}"] for k in CORE])
    def months(split):
        return table(["MSE difference","1 month","2 months","3 months"],
                     [[name,*[pc(comp(key,split,"mse",h).percent) for h in (1,2,3)]] for key,name in PAIRS.items()])
    def sensitivity(split):
        rows=[]
        for k,label in PAIRS.items():
            r=comp(k,split)
            s=rob.loc[(k,split,"mse")]
            rows.append([label,f"{int(r.origins_lower)}/34",
                        f"{100*r.resample_low/r.second_mean:+.2f} to {100*r.resample_high/r.second_mean:+.2f}",
                        f"{s.leave_one_block_min_pct:+.2f} to {s.leave_one_block_max_pct:+.2f}",
                        pc(s.exclusion_pct)])
        return table(["MSE comparison","Date wins","Date range (%)","Omit a set (%)","Omit NONBORRES"],rows)
    def pandemic():
        return table(["Validation MSE","All dates","Omit Mar–Jun 2020","Omit all of 2020"],
            [[label,pc(comp(key,"validation").percent),pc(exclusion.loc[(key,"spring_2020","mse"),"percent"]),
             pc(exclusion.loc[(key,"all_2020","mse"),"percent"])] for key,label in PAIRS.items()])
    def direct_table():
        return table(["Auxiliary group","Validation MSE","Test MSE"],
            [[NAMES[k],*[pc(-direct.loc[(k,split),"direct_gain_pct"]) for split in SPLITS]] for k in CORE])
    def rank_table():
        aux=cand.copy()
        aux["pc_order"]=aux.common.rank(ascending=False)
        aux["gain_order"]=aux.gain.rank(ascending=False)
        rows=[]
        for r in aux.sort_values("gain_order").itertuples():
            rows.append([r.series,int(r.pc_order),int(r.gain_order),f"{r.gain1:.2f}",f"{r.gain2:.2f}",
                         f"{r.gain3:.2f}",f"{r.gain:.2f}"])
        return table(["Indicator","PCA rank","Forecast rank","1 mo.","2 mo.","3 mo.","Avg. gain (%)"],rows)

    def highlights():
        rows=[]
        for name in ["S&P div yield","BAA"]:
            rec=cand[cand.series==name].iloc[0]
            ti=indicators.loc[(name,"test",3)]
            rows.append([name,int(1+(cand.common>rec.common).sum()),int(1+(cand.gain>rec.gain).sum()),
                         f"{rec.gain:.2f}",f"{rec.gain3:.2f}",f"{100*(1-ti.mse/ti.base_mse):.2f}"])
        return table(["Indicator","PCA rank","Forecast rank","Avg. gain","3-mo. gain","3-mo. test gain"],rows)
    def headline(key):
        return f"{pc(comp(key,'validation').percent)} in validation and {pc(comp(key,'test').percent)} on test dates"
    def conclusion(key):
        vals=[comp(key,s,k).percent for s in SPLITS for k in ("mse","mae")]
        if max(vals)<0:
            return "The first group lowered both errors in both periods."
        if min(vals)>0:
            return "The first group raised both errors in both periods."
        return "The direction varied by period or error measure."
    lasso3=comp("middle_minus_no_lasso","test","mse",3)
    order=["random","unrestricted","cap_40","cap_50","target_only","zero"]
    out=OUT/"INDPRO_Economic_Relevance.html"
    title="Do economically relevant auxiliaries help PatchTST?"
    content=f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head><body><main>
<header><div class="tag">VIP research &nbsp; / &nbsp; Industrial production &nbsp; / &nbsp; FRED-MD 2026-09</div>
<h1>{title}</h1>
<p class="lead">The current PCA ranking measures how strongly each series moves with a common factor. We tested that ranking, the two LASSO picks, and a separate ranking based on how much each indicator improved a forecast of INDPRO.</p></header>
<aside><b>How to read the results</b>
<p>Each comparison changes the auxiliary training pool. PatchTST learns to forecast each series from its own history. When forecasting INDPRO it sees only past INDPRO growth. An indicator can help forecast INDPRO directly yet teach the shared model little about forecasting other series.</p></aside>
<p><b>Common score.</b> Moving from low to high scores changed MSE by {headline('high_minus_low')}. {conclusion("high_minus_low")}</p>
<p><b>LASSO.</b> Keeping both picks changed MSE by {headline('middle_minus_no_lasso')}. At three months, their test MSE difference was {pc(lasso3.percent)}. They won {int(lasso3.blocks_lower)} of 20 matched sets at that horizon.</p>
<p><b>Predictive relevance.</b> Moving from weaker to stronger target-specific forecasts changed MSE by {headline('stronger_minus_weaker')}. {conclusion("stronger_minus_weaker")}</p>
<p class="small">500 new fits across five seeds and 20 matched sets. Changes compare mean errors, with negative values favoring the first group. Win counts are descriptive. The same economic dates and many of the same series appear in multiple comparisons.</p>
<h2>01 &nbsp; Matched PatchTST results</h2>
<h3>Validation · 2020–2022</h3>{compare_table('validation')}{plot(gaps,'validation',m)}
<h3>Test · 2023–2025</h3>{compare_table('test')}{plot(gaps,'test',m)}
<p class="small">The first two win columns count comparisons within the same matched set and seed. The last column compares each set’s average MSE across the five seeds. We used the previous test dates for exploration. The results need new forecast periods for confirmation.</p>
<h3>Errors in monthly log-growth units</h3>{units(CORE)}
<p>The middle pool contains BAA and S&amp;P dividend yield. The replacement pool changes those two slots alone. The predictive comparison holds both picks fixed. It reuses one of the three original pools per set and adds one matched counterpart. Compare rows only within their intended groups.</p>
<h3>Previously run controls on the same dates</h3>{units(order)}
<p class="small">These controls reuse the earlier five-seed fits and one deterministic zero-growth forecast. INDPRO only uses 500 target updates. Each mixed model uses 200 target and 300 auxiliary updates. The two capped pools and the original selector differ in several properties.</p>
<h2>02 &nbsp; Why the common score gives the same ranking across horizons</h2>
<p>The automatic PCA rule retained just one component in every one of eight refits ending in 1998, 2001, 2004, 2007, 2010, 2013, 2016 and 2019. In the 2019 fit that component explained {100*d['pc1_share']:.2f}% of standardized auxiliary variance.</p>
<p>Each indicator’s reconstructed common component is a scaled copy of PC1 plus a constant. Its absolute correlation with future INDPRO is the same for every nonzero loading. The absolute correlations at months one, two and three were {', '.join(f'{i:.3f}' for i in d['abs_target_correlation'])}. Their mean is the same multiplier for all 124 indicators.</p>
<aside><b>2019 common score</b><p>{d['common_multiplier']:.6f} × standard deviation of the indicator’s reconstructed common component ÷ standard deviation of the indicator.</p></aside>
<p>Ranking by that standard-deviation ratio alone reproduces the entire order. With this predictor panel and one component fixed, a different nonzero target multiplier cannot reorder the candidates. Excluding another target from the panel or retaining multiple factors could change that result. The separate LASSO score can still use target-specific information.</p>
<h2>03 &nbsp; A target-specific measure of relevance</h2>
<p>Using training data alone, we compared a direct linear forecast using the last three INDPRO growth rates with the same model plus one candidate’s latest value. We refit annually, starting in December 1999 with 20 years of history. Every training label was available by its cutoff. We scored 238 rolling origins through September 2019, with outcomes ending in December 2019.</p>
<p>We computed the percent reduction in squared error at each horizon, averaged the three gains, and ranked candidates by that average. {int((cand.gain>0).sum())} of 124 candidates improved the baseline. The rank correlation with the PCA score was {d['score_vs_gain_spearman']:.3f}. A pool’s predictive rank is the mean of its 15 percentile ranks. Ranks reduce sensitivity to the extreme training loss for NONBORRES.</p>
<h3>What the two LASSO picks predict directly</h3>
{highlights()}
<p class="small">Gains in this table are percentages. Positive numbers mean a smaller error for the direct regression. Ranks and the first two gain columns use training folds. The last column uses the 34 test origins. Both nonzero LASSO coefficients came from the three-month horizon.</p>
<details><summary>All 124 indicators ranked by training forecast improvement</summary>{rank_table()}</details>
<details><summary>Direct forecasts on validation and test dates</summary>
<p>Here the indicator is an input. Each number is the change in average MSE from adding one series to the three-lag INDPRO forecast. We average losses across individual regressions, series and sets. Negative values favor adding the series. We use 2019 coefficients, revised data, and assume the latest monthly observations are available at the origin. A missing value falls back to the INDPRO-only regression.</p>
{direct_table()}</details>
<h2>04 &nbsp; What we held constant</h2>{matching()}
<p>We varied the common score across low, middle and high groups while retaining the two LASSO picks. Within each set the maximum spread was limited to 0.005 for average lag-one autocorrelation and 0.004 for mean absolute pairwise correlation. We also restricted lag-two and lag-three autocorrelation, variation in lag-one persistence and the largest absolute correlation. Mean |r| averages all 105 pairs. Individual pairwise correlations can still be high.</p>
<p>For the LASSO comparison, all 13 other series kept their exact training slots. The replacements had zero LASSO scores. We limited the pool’s common-score change to 0.0035, its lag-one change to 0.010, and its redundancy change to 0.005. The two-pick comparison does not identify the contribution of either pick alone.</p>
<p>For the predictive comparison, the common score, lag-one autocorrelation and redundancy in each pair differed by at most 0.002, 0.008 and 0.004 respectively. The searches used only training data. These are matched comparisons, and sectors, volatility patterns and individual names can still vary.</p>
<h2>05 &nbsp; Forecast horizons and stability</h2>
<h3>Validation</h3>{months('validation')}
<h3>Test</h3>{months('test')}
<h3>How much do the dates and matched sets matter?</h3>
<p>We averaged each date’s losses over comparable fits. The date range gives the middle 95% of 10,000 paired circular resamples in six-origin blocks. It expresses the gap as a percentage of the original second-group MSE. The next range drops each matched set once. The final column removes whole comparisons that used NONBORRES. The ranges describe this sample. They do not quantify uncertainty in a new economic regime.</p>
<h3>Validation</h3>{sensitivity('validation')}
<h3>Test</h3>{sensitivity('test')}
<details><summary>Validation without the initial pandemic shock</summary>
<p>After observing preliminary validation differences, we repeated scoring after removing every three-month forecast window touching the indicated period. Windows can still contain those dates in the input history. The models and pool definitions stayed fixed.</p>{pandemic()}</details>
<h2>06 &nbsp; Reproduction</h2>
<p>We used the September 2026 vintage of FRED-MD, transformed monthly data, and a January 1980 through December 2019 training period. Scaling used those 480 months only. Each evaluation period contains 34 rolling origins with three forecast months each. Every horizon and origin receives equal weight before averaging over runs.</p>
<p>Each fit used the original univariate PatchTST architecture with 24 input months, three forecast months and 500 optimizer updates in batches of 32. Matched fits within each seed share starting weights, the INDPRO examples, auxiliary dates, slot counts and update order. Each auxiliary provided 640 examples. We verified the saved batch hashes, replayed the score calculations, and recomputed losses from the individual forecasts.</p>
<p class="small">The primary design contains 60 common-score pools and 20 replacement pools. The predictive comparison adds 20 new pools. All 100 distinct pools used seeds 0 through 4. The 25 reused neural controls and zero forecast are outside the 500-fit count.</p>
</main></body></html>"""
    out.write_text(content,encoding="utf-8")
    print(out)


if __name__=="__main__":
    render()
