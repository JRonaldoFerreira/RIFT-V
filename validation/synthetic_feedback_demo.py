"""Synthetic feedback illustration only. No serial connection or hardware calls."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from riftv.config import AdaptiveConfig
from riftv.adaptive_search import AdaptiveSearch,RegisterFault
from riftv.adaptive_campaign import AdaptiveCampaign
out=Path("validation/synthetic_feedback")
pool=[RegisterFault(3,0,1,16,i) for i in range(5)]
def simulated(group):
    bits=tuple(f.bit for f in group)
    asr=.1 if len(group)==1 else .2
    if bits==(0,): asr=.3
    if bits==(0,3): asr=.8
    if bits==(0,3,4): asr=1.
    return dict(asr_integral=asr,preservation_integral=1.,availability=1.,
                application_coverage=1.,source_attempts=8,control_attempts=65,elapsed_s=0.)
cfg=AdaptiveConfig(max_group_size=3,beam_width=1,max_group_evaluations=14)
search=AdaptiveSearch(cfg,pool,simulated,out,"SYNTHETIC_FEEDBACK_ONLY")
search.run()
search.run("random",42)
search.run("exhaustive")
exporter=object.__new__(AdaptiveCampaign)
exporter.out=out
exporter._exports(search)
svg=out/"anytime_asr.svg"
svg.write_text(svg.read_text().replace("Anytime ASR (feasible results; search split)",
                                      "SIMULATED FEEDBACK - no hardware measurements"))
meta={"backend":"synthetic evaluator","hardware_evaluations":0,
      "scope":"Assigned scores illustrate feedback, budgets and anytime exports; not experimental results.",
      "methods":search.summaries}
(out/"simulation_manifest.json").write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2),flush=True)
