"""WER from a results dir's per_segment.tsv, also excluding calib segments whose turbo reference itself is a
repetition loop (> 200 reference words in a <= 25 s clip). Prints numbers only."""
import csv, sys
csv.field_size_limit(10**9)
for d in sys.argv[1:]:
    r = list(csv.DictReader(open(d + "/per_segment.tsv"), delimiter="\t"))
    E = sum(int(x["errors"]) for x in r); N = sum(len(x["ref_norm"].split()) for x in r)
    k = [x for x in r if len(x["ref_norm"].split()) <= 200]
    E2 = sum(int(x["errors"]) for x in k); N2 = sum(len(x["ref_norm"].split()) for x in k)
    print(d.split("/results/")[1], f"WER {100*E/N:.2f}% ({E}/{N}); excluding {len(r)-len(k)} looped refs: {100*E2/N2:.2f}% ({E2}/{N2})")
