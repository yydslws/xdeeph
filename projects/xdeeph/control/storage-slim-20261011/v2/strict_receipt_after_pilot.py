"""Run only after first pilot has ended. Put provenance sidecars on local scratch."""
from pathlib import Path
B=Path(__file__).resolve().parent;assert (B/'pilot-compact-recomputed.json').exists()
p=B/'storage_slim.py';s=p.read_text()
s=s.replace("cp=self.dest/'config.toml'","cp=self.scratch/'config.toml'")
s=s.replace("(self.dest/'inference.log')","(self.scratch/'inference.log')")
s=s.replace("str(self.dest/'runtime.json')","str(self.scratch/'runtime.json')")
s=s.replace("(self.dest/'runtime.json')","(self.scratch/'runtime.json')")
s=s.replace("  self.receipt['runtime']=runtime", "  self.receipt['runtime']=runtime\n  self.receipt['inference_log']=(self.scratch/'inference.log').read_text()")
s=s.replace("  self.receipt.update(status='statistics_and_archives_verified'", "  if (self.scratch/'inference.log').exists():self.receipt['inference_log']=(self.scratch/'inference.log').read_text()\n  self.receipt.update(status='statistics_and_archives_verified'")
p.write_text(s)
# Ordered legacy runner uses config.toml / auxiliary JSON beside its passed directory.
p=B/'bs1-remeasure-slim.py';s=p.read_text().replace("t.dest/'job.json'","t.scratch/'job.json'").replace("t.dest/'profile.json'","t.scratch/'profile.json'").replace("t.dest/'output-path.json'","t.scratch/'output-path.json'").replace("str(t.dest)]","str(t.scratch)]").replace("t.dest/'actual-batches.json'","t.scratch/'actual-batches.json'")
s=s.replace("  actual={}","  actual={}")
s=s.replace("batches=json.loads((t.scratch/'actual-batches.json').read_text());actual={}","batches=json.loads((t.scratch/'actual-batches.json').read_text());t.receipt['actual_batches']=batches;actual={}")
p.write_text(s)
p=B/'mechanism-slim.py';s=p.read_text().replace("receipt=read(dest/'runtime.json')","receipt=t.receipt['runtime']");p.write_text(s)
p=B/'wide-slim.py';s=p.read_text().replace("save(t.dest/'generated-input-manifest.json',built)","save(t.scratch/'generated-input-manifest.json',built);t.receipt['generated_input_manifest']=built");p.write_text(s)
p=B/'storage_slim.py';s=p.read_text().replace("p.suffix=='.csv' or", "p.suffix in {'.csv','.npz','.npy'} or");p.write_text(s)
