def mean(values):
    return sum(values) / len(values)


def median(values):
    if not values:
        raise ValueError("median of an empty list")
    s = sorted(values)
    k = len(s)
    return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2
