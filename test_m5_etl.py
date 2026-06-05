from argparse import Namespace
from pathlib import Path

from m5_etl import extract, validate_bundle_dir


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_extract_accepts_subset_bundle_layout(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "m5bundle"
    bundle_dir.mkdir()
    _write(bundle_dir / "calendar_subset.csv", "d,date,wm_yr_wk\n1,2011-01-01,11101\n")
    _write(bundle_dir / "sell_prices_subset.csv", "store_id,item_id,wm_yr_wk,sell_price\nA,abc,11101,1.0\n")
    _write(
        bundle_dir / "sales_train_validation_subset.csv",
        "id,item_id,dept_id,cat_id,store_id,state_id,d_1000\nx,abc,d1,c1,A,CA,1\n",
    )

    args = Namespace(
        bundle_dir=str(bundle_dir),
        work_dir=str(tmp_path / "work"),
        models_dir=str(tmp_path / "models"),
        run_id="subset-layout",
        version="v1",
        model_type="hist_gradient_boosting",
        max_train_rows="0",
        transform_chunk_series="500",
        learning_rate=None,
        n_estimators=None,
        num_leaves=None,
        max_depth=None,
    )

    extract(args)

    raw_dir = Path(args.work_dir) / "subset-layout" / "raw"
    assert (raw_dir / "calendar.csv").exists()
    assert (raw_dir / "sell_prices.csv").exists()
    assert (raw_dir / "sales_train_validation.csv").exists()
    assert validate_bundle_dir(raw_dir) == "sales_train_validation.csv"
