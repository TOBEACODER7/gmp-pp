```bash
git clone git@github.com:TOBEACODER7/gmp-pp.git gmp_pp
cd gmp_pp/..
python -m pip install numpy matplotlib tikzplotlib ucimlrepo
```

```bash
for dataset in adult student_performance heart_disease; do PYTHONPATH=. python -m gmp_pp.experiments.runner --dataset "$dataset" --mode Original --methods deterministic --queries sum,count,average --count-semantics match --output "logs/results/${dataset}_deterministic_match_count_3queries_original.jsonl"; done
```

```bash
for dataset in adult student_performance heart_disease; do PYTHONPATH=. python -m gmp_pp.experiments.runner --dataset "$dataset" --mode Original --methods distribution_relaxation --queries sum,count,average --count-semantics match --output "logs/results/${dataset}_match_count_3queries_original.jsonl"; done
```

```bash
for dataset in adult student_performance heart_disease; do PYTHONPATH=. python -m gmp_pp.experiments.runner --dataset "$dataset" --mode Original --methods group_distribution --queries sum,count,average --count-semantics match --output "logs/results/${dataset}_group_distribution_match_count_3queries_original.jsonl"; done
```

```bash
for dataset in adult student_performance heart_disease; do PYTHONPATH=. python -m gmp_pp.experiments.runner --dataset "$dataset" --mode Original --methods group_distribution_attendance --queries sum,count,average --count-semantics match --output "logs/results/${dataset}_group_distribution_attendance_match_count_3queries_original.jsonl"; done
```

```bash
PYTHONPATH=. python -m gmp_pp.experiments.plotting --input logs/results/adult_deterministic_match_count_3queries_original.jsonl --output fig/adult/adult_deterministic_match_count_3queries_original_single_change_queries.pdf --dataset adult --secret-type single_change --method ours_deterministic --queries sum,count,average
```
