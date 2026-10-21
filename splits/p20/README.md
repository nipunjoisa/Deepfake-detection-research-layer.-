# Prompt 20 hold-out split files

Built by `scripts/make_p20_splits.py` from `manifests/genvidbench_r1.parquet` (data root), the project iid split
`splits/genvidbench_r1_split_iid.csv.gz` and `reports/data/exclusions.csv`; checked by `tests/test_p20_splits.py`.
Location note: the prompt says `data/splits/`; `/data/` is gitignored and these files must be in git, so they live here.

| file | trained on (role=train) | val (model selection) | test_seen | test hold-out (`in_test_holdout`) |
|---|---|---|---|---|
| holdout_pika.csv.gz | iid train, all labelled except every Pika fake | iid val without Pika | iid test without Pika | all 13,484 built Pika fakes + 2,027 test-split Vript reals |
| holdout_svd.csv.gz | iid train except every SVD fake | iid val without SVD | iid test without SVD | all 13,369 SVD fakes + 1,341 test-split HD-VG reals |
| holdout_pair1.csv.gz | iid train of Pair2 only | Pair2 val | Pair2 test | Pair1 test split (5,401 fake + 2,027 real) |
| holdout_pair2.csv.gz | iid train of Pair1 only | Pair1 val | Pair1 test | Pair2 test split (5,446 fake + 1,341 real) |

Columns: `video_id` (= manifest sample_id), `role` (train / val / test_seen / excluded_blank / none), `in_test_holdout`,
`holdout_clean`, `group_id`, `split_iid`, `label`, `generator_or_method`, `pair`.
- Rules: the hold-out sets are **never** used for model selection, early stopping or tuning; validation uses the
  seen-distribution `val` role only. eval_only (6.7m) and the 54 excluded videos are not trained on (6.7m rows: role none).
  Videos with a constant frame (493 labelled, all real) get `excluded_blank` instead of `train`; they stay in val/test.
- `holdout_clean`: Pika (or SVD) fakes from train/val groups share their VidProM prompt (or HD-VG pair_id) with clips that
  remain in training, so the full hold-out has content overlap with training. The `holdout_clean` rows are the hold-out
  videos whose group is in the test split: the leak-free subset (Pika 1,348 fakes + 2,027 reals; SVD 1,333 + 1,341).
  Report both.
- The harness reads these with `data.split_csv=splits/p20/<file>`, `data.split_column=role` (files keyed by `video_id`).
