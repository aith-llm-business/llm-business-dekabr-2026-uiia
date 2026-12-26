"""Published reference rates in USD per million tokens."""

RATES = {
    "claude-sonnet-5-5": (2, 10, 0.1, 2.5),
    "openai/gpt-oss-20b": (0.17, 0.36, 0.09, None),
}


def price(row):
    if row["cost_usd"] is not None:
        return row["cost_usd"]
    if not row["calls"]:
        return 0
    inp, out = row["input_tokens"], row["output_tokens"]
    if inp is None or out is None:
        return None
    read, write = row["cache_read"] or 0, row["cache_write"] or 0
    a, b, c, d = RATES[row["model"]]
    if read + write > inp or (write and d is None):
        return None
    return ((inp - read - write) * a + out * b + read * c + write * (d or 0)) / 1e6
