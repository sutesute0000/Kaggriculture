# 要件定義（現行・全量）

実装されている通りの仕様。**実測: MILP $56,343 / 貪欲 $40,554**（4シード）、テスト121件パス。

```
[事実]   recipes.py    CSV由来のオペレーション表（実機検証済み）
         market.py     価格関数（環境と完全一致）
              ↓
[販売]   sales.py      v_hat / cash_value / cash_realization_day を投資層へ供給
              ↓
[投資]   invest_milp.py  time-indexed MILP（本命）
         portfolio.py    貪欲版（フォールバック）
         valuation.py    貪欲版が使う限界利益
              ↓ x[i,t] → 本日の着手 {レシピ: 数量}
[オペ]   operations.py 配置・経路・最小ユニット数
         executor.py   recipe.ops[age] を解釈する各ターンのop
              ↓
[統合]   farm_agent.py
```

---

## 1. 事実層（不変）

`recipes.py` が唯一の真実。レシピごとに経過日 `age` に対して:

| | 内容 |
| :--- | :--- |
| `ops[age]` | その日のop列（CSV由来） |
| `units(age)` | その日の収穫量 |
| `occupancy()` | 占有日数（家畜は -1 = 常設） |
| `unit_cost` | 種代・動物代 |
| `fertilizer_used()` | 生涯の施肥回数 |

`market.py` は価格関数を環境と完全一致で複製。両モジュールとも回帰テストで保証。

---

## 2. 販売層 → 投資層の契約（`sales.py`）

**投資層は市場モデルを直接読まない。** 販売層が3つの値を供給する。

| 関数 | 意味 |
| :--- | :--- |
| `economic_value(product, harvest_day)` | `v_hat`。1単位を生成することの価値。目的関数に入る |
| `cash_value(product, harvest_day)` | 流動性残高に計上できる金額。清算価値 |
| `cash_realization_day(product, harvest_day)` | それが現金になる日。`sale_lag`（既定1日）後 |

**経済価値と現金化価値は意図的に別物**。ある商品が後で売れば高くても、
早い土地購入を賄えるのは低い清算価値だけ。

### `SalesValueTable`
- イミュータブル。`(product, harvest_day)` で一意
- **キー欠落は `KeyError`**。新商品が黙って0評価で目的関数から消えるのを防ぐ
- `volume_limits` で商品ごとの販売可能量に上限を置ける

### `from_market()` — 暫定の販売方針
- `economic_value` = 観測在庫と `committed_volume`（既に畑にある生産）の**先**から
  `reference_volume`(既定200) 単位ぶんの累積収入の平均。凹曲線を `v_hat` に圧縮したもの。
  committed を先に進めるのが要点で、**毎回同じ需要曲線の手つかずの頂点を主張するのを防ぐ**
- `cash_value` = その参照ブロックの**最終単位の価格**。保守的な清算値（最初の1個の価格ではない）
- `final_sale_day`(既定29) より後に現金化される分は economic/cash とも **0**。
  売れない終端在庫は利益でも資金でもない
- 町需要も相手も予測しない。将来の販売最適化が同じAPIで差し替えられる

---

## 3. 投資層（`invest_milp.py`）

### 意思決定変数
```
x[i,t] ∈ Z₊   day t に投資案件 i を開始する数量
```
座標・経路・人数・移動・オペレーション能力の概念は**一切持たない**。

### 制約
```
土地   Σ_{i, s≤t} a[i,t−s] x[i,s] + background_land[t] ≤ A[t]      全 t
資金   B[t] = B[t−1] + CashIn[t] − InvestmentCost[t] − LandCost[t]
       B[t] ≥ 0                                                     全 t
```
- `A[t]` は固定開放スケジュールから既知
- `background_occupancy` は既存農場の占有。**空き容量と取り違えられないよう別引数**
- `exogenous_cash_in/out` で既存農場のキャッシュフローを外生で渡す
- `harvest_limit` で商品ごとの産出上限

### 目的関数
```
max Σ_{i,t} economic_value(p, h) · Harvest[i,t](x) − InvestmentCost(x)
```

### 先送り対策 — 辞書式順序
地平線最適な計画は「今日は植えず day20 から」を返しうる。翌日解き直すと「day21 から」になり
**永久に着手しない**（ローリングホライズンの先送り）。

`lexicographic=True` + `objective_quantum` で、**同一価値なら早い着手を選ぶ**。
全係数が quantum の整数倍なら主目的を整数ティックで表現でき、
1ティックを最大の遅延差より大きく取ることで**1回のソルバー呼び出しで厳密な辞書式解**が得られる。

### 有限期間モデル
`final_day` 以降の占有・費用・産出は問題に存在しない。終端価値や継続債務を付けたい場合は
value/cash 系列で**明示的に**渡す。暗黙の尾を仮定しない。

### 結果の型
`InvestmentPlan(status, today, schedule, objective_value, cash_balance, land_used, message)`
- `status` は `SolveStatus` の enum。**`OPTIMAL` のみ実行可能**（`executable`）
- `starts_today` が本日の着手

---

## 4. オペレーション層（`operations.py` / `executor.py`）

投資層が決めたら、**当日タスクはCSVから完全確定**する。不確定要素ゼロの探索。

### 当日タスク（厳密）
```
tile_ops(tile, recipe, day):
    雑草            → ["DIG"]
    age ≥ len(ops)  → 収穫が残れば ["HARVEST"]、なければ ["DIG"]
    それ以外        → recipe.ops[age] のうち未達成のもの
```

### ルートコスト（厳密）
```
cost(route) = 品目ごとに1 PICKUP + 出庫距離 + 隣接移動 + Σ当日の実オペ数
```

### 決定
1. **配置** `place()` — 同レシピを固めて蛇行順に空きタイルへ
2. **必要人数** — `pack()` の first-fit が返すルート数そのもの
3. **負荷分散** `balance()` — 最も重いルートの端タイルを最も軽いルートへ渡す
4. **訪問順** `two_opt()` — **先頭タイルは固定**（自由にすると着手順が崩れて悪化）
5. **各ターンのop** `executor.next_op` — `recipe.ops[age]` の未達成・実行可能な先頭

### 目的関数
```
minimize |routes|   s.t. 作業のある全タイルが正確に1ルートに乗り、各ルート ≤ 22
```
**落とさない。** 水やり窓の余裕はゼロで、1回落とすと1個が永久に消える。

### 1日の流れ
```
hour 0   資材購入（種・飼料・肥料・動物）+ 土地購入 + HIRE（枠の残り）
hour 1   HIRE の残り + 販売（SELL_HOUR）
hour 2〜23  ルート掃引（作業予算 22ターン）
```
hour 0/1 を市場ターンにするのは、**作業開始前に資材を倉庫に揃える**ため。
資材が無いopは `next_op` が飛ばし、飛ばされたタイルは進捗を進めるので、
発注が遅れると全タイルを素通りして PASS になる。

---

## 5. 販売層（実行）

`SELL_HOUR = 1` の固定ターンに、倉庫在庫のうちオペレーションが入力として必要とする分を
除いた全量を売却。価格$1のものは売らない（在庫に加算されず床が下がらないため）。
**倉庫を保管に使わない。**

---

## 6. 固定パラメータ

| 項目 | 値 |
| :--- | :--- |
| エリア開放 | `LAND_SCHEDULE = {7: 1, 12: 2}` — day7 に2区画目、day12 に3区画目 |
| 第4区画 | **開放しない** |
| 最終日 | 投資を行わず、`SELL_HOUR` の販売のみ |
| 販売ターン | `SELL_HOUR = 1` |
| ルート予算 | 22ターン（24 − 市場ターン2） |
| 投資器 | `investor="greedy"`（既定） / `"milp"` |

---

## 7. 現状と未解決

| | 平均（4シード） |
| :--- | ---: |
| **MILP** | **$56,343** |
| 貪欲 | $40,554 |

| # | 未解決 |
| :--- | :--- |
| 1 | **既定が `greedy`** のまま。MILPが上回っているので切り替え判断が必要 |
| 2 | **PuLP/HiGHS が提出バンドルに入っていない**。MILPを既定にするなら依存を解決する必要がある |
| 3 | 町需要の先読み未実装。`from_market` は当日価格のみで、苺 $128→$217・羊毛 $206→$235 の上昇を捉えない |
| 4 | 相手の供給予測なし |
| 5 | 下振れ（seed16 で牛乳が$15に落ちる等）は投資層が町需要を見ないことに起因 |
| 6 | 死蔵: `routing.py`、`lp_plan.py`、`agent.py`(EggEngine)、コンストラクタ引数7個 |
