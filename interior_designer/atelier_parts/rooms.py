"""部屋の傾きを測る。絵の中のまっすぐな縁を拾い、柱や窓の縦の線が向かう点から決める。

部屋を見下ろす・見上げると、縦の線は 1 つの点へ向かって斜めになる。それは正しい形なので、線 1 本ずつの傾きでは崩れと決めない。
縦の線の向かう点を求め、絵の真ん中での傾きだけを、部屋の傾きとする。
"""
from __future__ import annotations

import math

import numpy as np

SIDE = 640             # 測るときの長い辺（画素）
LENGTH_LEAST = 0.05    # 線とみる長さの、長い辺に対する割合の下限
WAYS = 16              # 縁の向きを分ける数
UPRIGHT = 30           # 縦の線とみる、縦からの傾きの上限（度）
FIT = 3.0              # 線が点へ向かっているとみる、向きの差（度）。手描きの柱と窓は 2 度ほど揺れる
UPRIGHT_LINES = 15     # 傾きを決めるのに要る、1 つの点へそろう縦の線の本数。部屋でない絵では、髪や服の縁が十数本そろうことがある
UPRIGHT_SHARE = 0.45   # 縦の線のうち 1 つの点へそろう長さの割合。椅子の脚やカーテンはそろわない
LEAN_MOST = 4.0        # 部屋の傾きの上限（度）。模型の描いた正しい部屋 8 枚では最大 3.2
TRIES = 600
SETTLE = 6             # 点を出し直す回数


def lines(light) -> np.ndarray:
    """絵の明るさ（0〜255 の 2 次元）の、まっすぐな縁。1 行が (x0, y0, x1, y1, 長さ)、元の絵の画素"""
    from scipy import ndimage
    scale = min(1.0, SIDE / max(light.shape))
    small = light.astype(float)
    if scale < 1:
        small = ndimage.zoom(ndimage.gaussian_filter(small, .4 / scale), scale, order=1)
    small = ndimage.gaussian_filter(small, 1.0)
    gx, gy = ndimage.sobel(small, 1) / 8, ndimage.sobel(small, 0) / 8
    size, way = np.hypot(gx, gy), np.arctan2(gy, gx)
    strong = size > max(1.5, float(np.percentile(size, 70)))
    least, found = LENGTH_LEAST * max(small.shape), []
    # 向きの近い縁のつながりを 1 本の線とみなす。帯を半分ずつ重ね、帯の境目の向きの線も切らない
    for k in range(WAYS):
        middle = (k + .5) * 2 * math.pi / WAYS - math.pi
        apart = np.abs((way - middle + math.pi) % (2 * math.pi) - math.pi)
        labels, _ = ndimage.label(strong & (apart < 4 / 3 * math.pi / WAYS), np.ones((3, 3)))
        for i, where in enumerate(ndimage.find_objects(labels), start=1):
            if math.hypot(where[0].stop - where[0].start, where[1].stop - where[1].start) < least:
                continue
            y, x = np.nonzero(labels[where] == i)
            weight = size[where][y, x]
            at = np.array([np.average(x, weights=weight), np.average(y, weights=weight)])
            values, vectors = np.linalg.eigh(np.cov(np.stack([x, y]), aweights=weight))
            u = vectors[:, 1]
            along = (x - at[0]) * u[0] + (y - at[1]) * u[1]
            length = along.max() - along.min()
            if length < least or math.sqrt(max(values[0], 0)) > max(1.6, .012 * length):   # 曲がった縁と太い塊
                continue
            corner = np.array([where[1].start, where[0].start])
            found.append((float(length), at + corner + u * along.min(), u))
    kept = []
    for length, start, u in sorted(found, key=lambda f: -f[0]):
        middle = start + u * length / 2
        # 重ねた帯で 2 回拾った同じ線
        if all(abs(v[0] * (middle - s)[1] - v[1] * (middle - s)[0]) >= 3 or abs(u[0] * v[1] - u[1] * v[0]) >= .05
               or not -.05 * n < (middle - s) @ v < 1.05 * n for n, s, v in kept):
            kept.append((length, start, u))
    return np.array([(*s, *(s + u * n), n) for n, s, u in kept]).reshape(-1, 5) / scale


def _lean(dx, dy):
    """縦からの傾き（度、-90〜90）"""
    return (np.degrees(np.arctan2(dx, dy)) + 90) % 180 - 90


def _upright(found, shape):
    """(絵の真ん中での傾き, そろう割合)。決められなければ傾きは None"""
    h, w = shape
    up = found[np.abs(_lean(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1])) <= UPRIGHT]
    if len(up) < UPRIGHT_LINES:
        return None, 0.0
    # 絵の真ん中を原点にし、長い辺の半分を 1 とする
    half, center, length = max(h, w) / 2, np.array([w / 2, h / 2]), up[:, 4]
    middle = ((up[:, :2] + up[:, 2:4]) / 2 - center) / half
    way = (up[:, 2:4] - up[:, :2]) / np.hypot(*(up[:, 2:4] - up[:, :2]).T)[:, None]
    through = np.c_[-way[:, 1], way[:, 0], way[:, 1] * middle[:, 0] - way[:, 0] * middle[:, 1]]   # 線の式

    def far(points):   # 絵の近くの点は、縦の線の向かう先でない
        return np.abs(points[:, 1]) > 1.2 * h / half * np.abs(points[:, 2])

    def reach(points):
        return np.hypot(points[:, :1] - middle[:, 0] * points[:, 2:], points[:, 1:2] - middle[:, 1] * points[:, 2:]) + 1e-9

    def fit(points):   # 点ごと、線ごとの当てはまり（1 は点へまっすぐ向かう線、0 は FIT 度より外れた線）
        miss = np.degrees(np.arcsin(np.clip(np.abs(points @ through.T) / reach(points), 0, 1)))
        return np.clip(1 - (miss / FIT) ** 2, 0, 1) ** 2

    i, j = np.triu_indices(len(up), 1)
    if len(i) > TRIES:
        chance = length[i] * length[j]
        pick = np.random.default_rng(0).choice(len(i), TRIES, replace=False, p=chance / chance.sum())
        i, j = i[pick], j[pick]
    points = np.cross(through[i], through[j])
    size = np.abs(points).max(axis=1)
    points = points[size > 1e-9] / size[size > 1e-9, None]
    points = points[far(points)]
    if not len(points):
        return None, 0.0
    point = points[[np.argmax(fit(points) @ length)]]
    # 2 本の線の交点は、その 2 本の揺れだけ外れる。そろう線の全部から点を出し直す
    for _ in range(SETTLE):
        weight = fit(point)[0] * length / reach(point)[0] ** 2
        again = np.linalg.eigh((through * weight[:, None]).T @ through)[1][:, :1].T
        if not far(again)[0]:
            break
        point = again
    on = fit(point)[0] > 0
    share = float(length[on].sum() / length.sum())
    if on.sum() < UPRIGHT_LINES or share < UPRIGHT_SHARE:
        return None, share
    return float(_lean(point[0, 0], point[0, 1])), share


def measure(light) -> dict:
    """部屋の傾き。{"readable", "lean": 絵の真ん中での縦の線の傾き（度）, "upright": 縦の線のそろう割合}"""
    found = lines(light)
    lean, share = _upright(found, light.shape)
    if lean is None:
        return {"readable": False, "applicable": False, "reason": "柱や窓の縦の線が、傾きを決められるほどそろっていません"}
    return {"readable": True, "lean": round(lean, 1), "upright": round(share, 2)}


def check(light, tilted: bool = False) -> dict:
    """部屋の検品。measure の値に "flaws": [知らせ] を足して返す。tilted は、カメラを傾けた絵や魚眼の頼みか"""
    got = {**measure(light), "flaws": []}
    if got["readable"] and not tilted and abs(got["lean"]) > LEAN_MOST:
        got["flaws"].append(f"部屋が傾いている（{abs(got['lean'])} 度）")
    return got
