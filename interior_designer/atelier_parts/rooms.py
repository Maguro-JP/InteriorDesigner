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
FIT = 1.5              # 線が点へ向かっているとみる、向きの差（度）
UPRIGHT_LINES = 12     # 傾きを決めるのに要る、縦の線の本数
UPRIGHT_SHARE = 0.4    # そのうち 1 つの点へそろう長さの割合。椅子の脚やカーテンはそろわない。0.32 の絵では、傾きの値が測るたびに 4 度動いた
LEAN_MOST = 4.0        # 部屋の傾きの上限（度）。模型の描いた正しい部屋 8 枚では最大 2.3
TRIES = 600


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


def _miss(found, point):
    """それぞれの線の向きと、線の真ん中から点（同次座標）への向きの差（度）"""
    mx, my = (found[:, 0] + found[:, 2]) / 2, (found[:, 1] + found[:, 3]) / 2
    dx, dy = found[:, 2] - found[:, 0], found[:, 3] - found[:, 1]
    tx, ty = point[0] - mx * point[2], point[1] - my * point[2]
    return np.degrees(np.arcsin(np.clip(np.abs(dx * ty - dy * tx) / (np.hypot(dx, dy) * np.hypot(tx, ty) + 1e-9), 0, 1)))


def _lean(dx, dy):
    """縦からの傾き（度、-90〜90）"""
    return (np.degrees(np.arctan2(dx, dy)) + 90) % 180 - 90


def _upright(found, shape):
    """(絵の真ん中での傾き, そろう割合)。決められなければ傾きは None"""
    h, w = shape
    up = found[np.abs(_lean(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1])) <= UPRIGHT]
    if len(up) < UPRIGHT_LINES:
        return None, 0.0
    ends = np.cross(np.c_[up[:, :2], np.ones(len(up))], np.c_[up[:, 2:4], np.ones(len(up))])
    i, j = np.triu_indices(len(up), 1)
    chance = up[i, 4] * up[j, 4]
    if len(i) > TRIES:
        pick = np.random.default_rng(0).choice(len(i), TRIES, replace=False, p=chance / chance.sum())
        i, j = i[pick], j[pick]
    best, share = None, 0.0
    for point in np.cross(ends[i], ends[j]):
        size = np.abs(point).max()
        if size < 1e-9:
            continue
        point = point / size
        if abs(point[1] - h / 2 * point[2]) <= 1.2 * h * abs(point[2]):   # 絵の近くの点は、縦の線の向かう先でない
            continue
        got = float(up[_miss(up, point) < FIT, 4].sum() / up[:, 4].sum())
        if got > share:
            best, share = point, got
    if best is None or share < UPRIGHT_SHARE:
        return None, share
    return float(_lean(best[0] - w / 2 * best[2], best[1] - h / 2 * best[2])), share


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
