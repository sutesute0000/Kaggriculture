# Kaggriculture

Kaggle の Kaggriculture（2人対戦の農場シミュレーション、30日 × 24ターン）に対する、
数理最適化ベースのエージェント。ヒューリスティックではなく、毎ターン解いた最適化の
結果で行動する。

## 3層構造

各層は他層の決定変数を直接最適化しない。層間では明示された状態・価格シグナル・
数量要求だけを受け渡す。

| 層 | 決めること | 実装 |
|---|---|---|
| **投資層** | どのタイルを何日目に何で埋めるか | `investment.py` + `invest_milp.py` |
| **オペレーション層** | 本日の配置・巡回経路・雇用人数・実行アクション | `operations.py` + `ops_milp.py` |
| **販売層** | 売却量とタイミング | `sales.py` |

- **投資層** — time-indexed MILP。`x[p,t]` = project p を day t に開始するタイル数。
  土地・資金・労務容量を制約に、季節終端の資金を最大化する。収益は市場の需要曲線を
  凹な区分線形に分解した「季節共有ラダー × 日別タイミング倍率」で評価する。
- **オペレーション層** — 集合被覆の最小費用問題。CSV 操作表の 1 セルを分割不可の
  `AtomicBundle` とし、その日の全 bundle を実行する経路と雇用人数を決める。賃金は
  `fib(n)`（n人目の雇用費）で凸。
- **販売層** — 市場価格モデルから価値シグナルと購入費ラダーを供給する。

## 要件定義

`docs/REQUIREMENTS.md` が唯一の要件定義。`docs/01`〜`docs/08` は履歴。
11節の **INV-1 〜 INV-12** が実装全体の不変条件で、たとえば

- **INV-1/2** 生産しただけでは市場在庫は変化しない。動かすのは売買と町需要だけ
- **INV-4/5** CSV の 1 セルは採用・棄却・実行の原子単位。半分だけ実行しない
- **INV-9** MILP と呼ぶモデルに非線形 `price()` を入れない
- **INV-12** 他層の決定変数を直接最適化しない

## 操作表

`Kaggriculture_operation_verified.csv` がオペレーションの一次資料。作物・家畜ごとに
経過日単位で必要な操作、収量、費用が入っている。環境ソースはその裏取りであって、
要件の出典は CSV とする。

## 使い方

```bash
python -m venv .venv && .venv/bin/pip install kaggle-environments pulp pytest

# テスト
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q

# 1エピソード
PYTHONPATH=src .venv/bin/python -c "
from kagg.evaluate import play
from kagg.farm_agent import FarmAgent
print(play(FarmAgent(investor='milp'), 'starter', seed=0, act_timeout=900))"

# 提出物（単一ファイル）を作って、アーカイブから1エピソード流して検証する
python scripts/build_submission.py
```

`scripts/build_submission.py` は `submission.py` を吐く。層ごとに分かれた
`src/kagg/` の各モジュールを逐語で埋め込み、読み込み時に `kagg.*` として登録するので、
`investment.marginal_npv` のような修飾名はそのまま解決する。

## 現在地

seed 0 の 1 シーズン（対 starter）:

| | |
|---|---:|
| 売上 | $118,314 |
| 仕入 | $47,422 |
| 賃金 | $8,233 |
| 最終資金 | $62,659 |

投資層 MILP の求解時間上限（既定 3 秒）が CPU 負荷で揺れるため、同一シードでも
実行ごとに幅が出る。この分散は未解決。
