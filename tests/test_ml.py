import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----


def test_apply_threshold_custom_boundary():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], threshold=0.3) == [1, 0]


def test_encode_labels_case_spaces_and_invalid():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_only_on_train():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_train_s, X_test_s, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)
    assert len(X_train_s) == 30
    assert len(X_test_s) == 10
    assert sum(y_test) == 3
    assert abs(X_train_s[:, 0].mean()) < 1e-6
    assert abs(X_train_s[:, 1].mean()) < 1e-6


def test_confusion_counts_order_and_fp_fn():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_zero_division():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)
    assert ml_utils.precision_recall([0, 0, 0], [1, 0, 0]) == (0.0, 0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


def test_prep_all_eight_cleaning_rules(tmp_path):
    csv_path = tmp_path / "mini_customers.csv"
    csv_path.write_text(
        "\n".join(
            [
                "customer_id,area,area_type,plan,monthly_fee,tenure_months,avg_speed_mbps,outages_last_3m,support_calls_last_3m,late_payments_last_6m,payment_mode,final_bill_raised,churned",
                ' MFN0001 , melur , rural , PLUS ,"Rs 1,099",12,75.5,1,2,0, UPI ,No, yes ',
                "MFN0001,melur,rural,plus,699,5,60.0,0,0,0,Cash,No,No",
                "MFN0002,Melur,Urban,basic,Rs 499,0,30.0,0,1,0,Cash,No,No",
                "MFN0003,Melur,Urban,Basic,499,-2,30.0,0,1,0,Cash,No,No",
                "MFN0004,Melur,Urban,Basic,499,,30.0,0,1,0,Cash,No,No",
                "MFN0005,Melur,Urban,Basic,499,6,30.0,0,1,0,Cash,No,maybe",
                "MFN0006,Avaniyapuram,urban,pro,999,8,,2,3,1,AutoPay,Yes,NO",
            ]
        ),
        encoding="utf-8",
    )

    raw = prep.load_raw(csv_path)
    raw_before = raw.copy()
    clean = prep.clean_customers(raw)

    assert raw.equals(raw_before)
    assert list(clean.columns) == list(raw.columns)
    assert list(clean.index) == [0, 1]
    assert clean.loc[0, "customer_id"] == "MFN0001"
    assert clean.loc[0, "area_type"] == "Rural"
    assert clean.loc[0, "plan"] == "Plus"
    assert clean.loc[0, "monthly_fee"] == 1099
    assert clean.loc[0, "churned"] == 1
    assert clean.loc[1, "plan"] == "Pro"
    assert clean.loc[1, "area_type"] == "Urban"
    assert clean.loc[1, "churned"] == 0
    assert pd.isna(clean.loc[1, "avg_speed_mbps"])
    assert pd.api.types.is_integer_dtype(clean["tenure_months"])
    assert pd.api.types.is_integer_dtype(clean["outages_last_3m"])
    assert pd.api.types.is_integer_dtype(clean["support_calls_last_3m"])
    assert pd.api.types.is_integer_dtype(clean["late_payments_last_6m"])


def test_prep_churn_rate_by(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert isinstance(rates, pd.Series)
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_cli_output(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text(
        "\n".join(
            [
                "customer_id,area,area_type,plan,monthly_fee,tenure_months,avg_speed_mbps,outages_last_3m,support_calls_last_3m,late_payments_last_6m,payment_mode,final_bill_raised,churned",
                "MFN0001,Melur,Rural,Plus,699,12,70.0,1,0,0,UPI,No,No",
                "MFN0002,Melur,Rural,Basic,499,6,,2,3,1,Cash,Yes,Yes",
            ]
        ),
        encoding="utf-8",
    )

    rc = prep.main([str(csv_path)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Raw rows: 2" in captured.out
    assert "Clean rows: 2" in captured.out
    assert "Churn rate: 50.0%" in captured.out
    assert "Missing avg_speed_mbps: 1" in captured.out
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_train_excludes_leakage_and_sensitive_features():
    for forbidden in ("customer_id", "area", "area_type", "final_bill_raised"):
        assert forbidden not in train.FEATURES


def test_train_pipeline_prevents_test_leakage():
    df_train = pd.DataFrame(
        {
            "tenure_months": [10, 20, 30, 40],
            "monthly_fee": [499, 699, 699, 999],
            "avg_speed_mbps": [10.0, 20.0, 30.0, None],
            "outages_last_3m": [0, 1, 2, 3],
            "support_calls_last_3m": [0, 1, 1, 2],
            "late_payments_last_6m": [0, 0, 1, 1],
            "plan": ["Basic", "Plus", "Plus", "Pro"],
            "payment_mode": ["UPI", "Cash", "AutoPay", "UPI"],
        }
    )
    y_train = pd.Series([0, 0, 1, 1])

    pipe = train.build_pipeline(train.LogisticRegression(max_iter=1000)).fit(df_train, y_train)
    learned_median = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"].statistics_[2]
    assert learned_median == 20.0


def test_train_logistic_balanced_metrics(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.LogisticRegression(max_iter=1000, class_weight="balanced")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    metrics = train.evaluate(pipe, X_test, y_test)
    assert metrics == {
        "accuracy": 0.68,
        "precision": 0.429,
        "recall": 0.6,
        "f1": 0.5,
        "confusion": [[78, 32], [16, 24]],
    }


def test_train_group_report_zero_churners_and_sorting():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "customers"] == 2
    assert report.loc["A", "actual_churn_pct"] == 0.0
    assert report.loc["A", "predicted_churn_pct"] == 50.0
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_tickets_clean_text_punctuation_and_tamil():
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    assert tickets.clean_text("இணையம் வேலை செய்யவில்லை") == ""


def test_tickets_train_evaluate_and_top_words():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, _ = tickets.train_and_evaluate(df)
    assert len(X_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]
    assert tickets.top_words(model, "billing") == ["bill", "for", "but", "payment", "month"]


def test_tickets_predict_and_needs_human_escalation():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])

    cat_ok, prob_ok = tickets.predict_ticket(model, "Net not working since morning")
    assert isinstance(cat_ok, str)
    assert isinstance(prob_ok, float)
    assert cat_ok == "no_connection"

    cat_short, prob_short = tickets.predict_ticket(model, "hello")
    assert cat_short == "needs_human"
    assert prob_short == 0.36

    cat_tamil, prob_tamil = tickets.predict_ticket(model, "இணையம் வேலை செய்யவில்லை")
    assert cat_tamil == "needs_human"
    assert prob_tamil == 0.28


def test_tickets_main_no_args_returns_usage_no_traceback(capsys):
    rc = tickets.main([])
    captured = capsys.readouterr()
    assert rc == 1
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err
    assert "Traceback" not in captured.err
