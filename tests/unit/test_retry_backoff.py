from langfuse._utils.retry import retry_delay_seconds


def test_retry_delay_seconds_clamps_negative_backoff_and_retries():
    delay = retry_delay_seconds(Exception("boom"), 0, -5.0)
    assert delay == 0.0
    non_negative = retry_delay_seconds(Exception("boom"), -2, 10.0)
    assert 0.0 <= non_negative <= 1.0
