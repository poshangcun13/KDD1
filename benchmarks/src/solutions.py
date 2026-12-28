from base import ca, np, read, res


def solution(name):
    for prefix in ("scaled_", "retry_", "fit_"):
        f = res / (prefix + name + ".json")
        if f.exists():
            d = read(f)
            if isinstance(d, list):
                return [np.load(ca / (m["name"] + ".npz"))["M"] for m in d], d
    raise ValueError(name)
