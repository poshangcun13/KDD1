"""Assign participants and stimuli to pilot and confirmation partitions. A reuses the T item order."""

from inventory import Path, json, np

rng = np.random.default_rng(172903)
sets = {}
for k, n, sub in [
    ("T", 200, list(range(1, 11))),
    ("A", 200, list(range(1, 11))),
    ("O", 64, list(range(101, 122)) + list(range(201, 223))),
]:
    if k == "T":
        ix = rng.permutation(n).reshape(5, -1)
    if k == "O":
        # stratify O by broad category. Keep duplicate animal names together
        ix = np.column_stack(
            (
                [rng.permutation(16).reshape(4, 4)]
                + [
                    np.array(
                        [[16, 29, 17, 19], [18, 26, 20, 22], [21, 31, 24, 28], [23, 25, 27, 30]]
                    )
                ]
                + [rng.permutation(16).reshape(4, 4) + 16 * j for j in [2, 3]]
            )
        )
    assert sorted(ix.ravel()) == list(range(n))
    disc = [1, 2] if k != "O" else [101, 102, 201, 202]
    sets[k] = dict(
        pilot=disc,
        hold=[x for x in sub if x not in disc],
        pilot_items=ix[:2].ravel().tolist(),
        hold_items=ix[2:].ravel().tolist(),
    )
Path("split.json").write_text(json.dumps(dict(seed=172903, sets=sets), indent=1))
names = """a child with dark hair|a child looking forward|a smiling adult with dark hair|an adult outside|a young child looking sideways|a smiling adult with a beard|a child with long hair|a smiling person in the shade|a person with dark hair|a smiling person wearing glasses|a smiling adult wearing a head covering|a child in a pink shirt|a smiling person with earrings|a smiling adult with long hair|a person with short black hair|a person with a short beard|an elephant walking|a dog sitting near a window|a horse with a bridle|a dog on a bench|a zebra grazing|a cow with a rope|a zebra on grass|a duck on water|a black and white cat|a small bird perched|a horse walking|a polar bear walking|a cat looking at the camera|an elephant near rocks|a polar bear in water|a black and white cow|a mountain peak|a sandy desert|a forest in autumn|a grassy hillside|a waterfall in a forest|a pond with trees|trees in spring|a building with columns|an abandoned gas station|a street lined with trees|a stone arch|a dark house|a white house|a stone church|a building on a street corner|a yellow apartment building|broccoli|a sliced lemon|carrots|a pile of citrus fruit|red apples|an orange|bananas|pasta with broccoli|an airplane in flight|a yellow kayak|a motor scooter|a bicycle|a blue hot air balloon|a yellow school bus|a green truck|a passenger train""".split(
    "|"
)
assert len(names) == 64
Path("orha_names.json").write_text(json.dumps(names, indent=1))
