# InteriorDesigner

[AtelIer](https://github.com/Maguro-JP/AtelIer) で、室内をより正確に描くための拡張です。Python（numpy、scipy）で作り、試験は unittest で流します。

## できること

- 部屋の傾きを測ります。柱・窓・棚の縦の線が向かう点を求め、絵の真ん中での傾きを度で返します
- 見下ろした部屋や見上げた部屋で、縦の線が斜めに見えるのは正しい形なので、崩れと言いません
- カメラを傾けた絵や魚眼を頼んだときは、傾きを崩れと言いません

床と壁の境目、家具の脚の数、奥行きの線のそろい方は、まだ確かめられません。

## 入れ方

AtelIer 0.1.513 以上の「ヘルプ」→「拡張（各 Designer）」で「InteriorDesigner」を選びます。

## 構成

| 置き場 | 中身 |
|---|---|
| `interior_designer/atelier_parts/` | AtelIer が読む部品。口の版は `__init__.py` に書く |
| `tests/atelier_parts/` | 部品の試験。AtelIer と合わせて流す |
| `docs/decisions.md` | 決めたことと理由 |

## 試験

AtelIer のリポジトリをとなりに置いて流します。

```bash
PYTHONPATH=../AtelIer ATELIER_INTERIOR_DIR=$PWD/interior_designer/atelier_parts python3 -m unittest discover -s tests/atelier_parts
```
