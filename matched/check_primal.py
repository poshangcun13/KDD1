from fit import cal, conf, ctr, folds, load_eeg, np, read, res, save, sha, unit
from scipy.linalg import cho_factor, cho_solve
import csv


def compute(k, Y, Z, ms):
    direct = {}
    for l in "TA" if k == "T" else "O":
        X = load_eeg(l)[:, :, :, 7:15].reshape(len(conf[l]["subjects"]), len(Y), 136)
        xs = []
        for a, b in folds(len(Y)):
            A = ctr(X[:, a])
            B = X[:, b] - X[:, a].mean(1, keepdims=True)
            weights = np.stack(
                [
                    cho_solve(cho_factor(u.T @ u + np.eye(136) * np.sum(u * u) / len(a)), v.T).T
                    for u, v in zip(A, B)
                ]
            )
            i, j = np.triu_indices(len(b), 1)
            z = []
            for M in ms:
                d, U = np.linalg.eigh(M)
                temp = []
                for R in [Y, Z]:
                    E = unit((R @ U) * np.sqrt(d))
                    pred = weights @ (A.swapaxes(1, 2) @ ctr(E[a]))
                    margin = np.sum((pred[:, i] - pred[:, j]) * (E[b[i]] - E[b[j]]), axis=-1)
                    temp.append(((margin > 1e-12) + 0.5 * (abs(margin) <= 1e-12)).mean(1))
                z.append(np.mean(temp, 0) * 100)
            xs.append(np.array(z).T)
        direct[l] = np.mean(xs, 0)
    return direct


def audit_main():
    g = read(res / "geometry.json")
    a = read(res / "audit.json")
    b = read(res / "evaluation.json")
    assert sha(res / "geometry.json") == b["geom"] and sha(res / "audit.json") == b["audit"]
    err = []
    detail = []
    summary = []
    for label, x in b["matched"].items():
        k = label[0]
        L, Y, Z, T, V = cal(k)
        q = g["pairs"][label]
        ms = np.load(q["path"])
        direct = compute(k, Y, Z, ms)
        for l, v in x.items():
            err.append(np.max(abs(direct[l] - v["items"])))
            for i, item in enumerate(direct[l]):
                detail.append([label, l, i + 1, *item, item[0] - item[1]])
            summary.append(
                [
                    label,
                    l,
                    *v["acc"],
                    v["gap"],
                    *v["ci"],
                    v["positive"],
                    *v["prompt"].copy()[0],
                    *v["prompt"].copy()[1],
                ]
            )

    def table(n, head, rows):
        with (res / (n + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(head.split("|"))
            w.writerows(rows)

    table("people", "condition|cohort|index|positive_pct|reverse_pct|gap_pp", detail)
    table(
        "contrasts",
        "condition|cohort|positive_pct|reverse_pct|gap_pp|lower|upper|n_positive|bare_positive_pct|bare_reverse_pct|template_positive_pct|template_reverse_pct",
        summary,
    )
    table(
        "geometry",
        "condition|sign|condition_number|metric_distance|mean_angle|max_angle|max_singular|distance_G|offdiag_mean|centered_distance_G|distance_F|bare_distance|template_distance|kernel_error|norm_error|cross_error",
        [
            [k, ["pos", "rev"][i], *x["values"][i], *x["other"][i], *x["errors"][i]]
            for k, x in a.items()
            for i in range(2)
        ],
    )
    assert len(detail) == 318 and max(err) < 1e-9
    s = dict(
        max_primal_error_pp=max(err),
        person_condition_records=len(detail),
        pairs=len(a),
        worst_rel=max(max(x["relative"]) for x in a.values()),
        worst_calibration=max(np.max(x["errors"]) for x in a.values()),
        positive_all=all(v[7] == len(conf[v[1]]["subjects"]) for v in summary),
    )
    print(s)
    save("validation", s)


if __name__ == "__main__":
    audit_main()
