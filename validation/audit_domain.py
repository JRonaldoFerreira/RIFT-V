import json
from pathlib import Path
from dataclasses import asdict
from riftv.config import load_config
from riftv.adaptive_sfi import import_sfi, split_images
from riftv.adaptive_search import GroupDomain
cfg=load_config("configs/registerfi_adaptive_com3_20261202.yaml")
out=Path("validation/current_sfi_audit")
out.mkdir(parents=True,exist_ok=True)
pool=import_sfi(cfg,out,split_images(cfg),strict=True)
domain=GroupDomain(pool,cfg.adaptive.max_group_size)
result={"physical_evaluations":0,"pool":[asdict(f) for f in pool],"valid_groups":domain.total,
        "groups_by_cardinality":domain.counts,
        "bucket_sizes":[len(b) for b in domain.buckets],
        "largest_compatible_bucket":max(map(len,domain.buckets),default=0)}
Path("validation/domain_audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
