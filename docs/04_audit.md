# 現行実装の監査

コードを読み直して見つけた欠陥の一覧。販売層は「翌日一括販売」で確定なので対象外。
各項目に **確認方法** を付けてある（推測ではなく、コードの該当行で確認済み）。

現状: 1区画 $52,965 / 3区画(D7,D12) $34,561 / 勝率100% / テスト85件

---

## 投資層

### I-1. 既に地面にある生産量が限界収入に反映されていない ★最重要

`portfolio.py:92` で `committed = {}` と毎回空から始まる。`valuation.rank(..., committed)` は
「この計画で新たに売ると決めた量」だけを見るので、**既に植わっている20枚のメロンが将来出す120個が
価格曲線に乗らない**。

結果、毎日「メロンが最良」と再発見して積み増す。市場が飽和していることは、
実際に売って価格が落ちてから初めて分かる。

**修正**: 立っているタイルの残り産出を `recipes.yield_at` から積算して `committed` の初期値にする。

```python
pipeline = {}
for pos, r in roles.items():
    if r is None: continue
    age = tile_age(...)
    pipeline[r.product] = pipeline.get(r.product, 0) + sum(r.units(k) for k in range(age+1, horizon))
mix = target_mix(..., committed=pipeline)
```

### I-2. 目標が現況を下回ると開発が完全に止まる ★

`farm_agent.py:143-146`:
```python
gap = n - standing.get(key, 0)
if gap > 0: wanted.extend(...)
```
現金が薄くて `mix` が小さくなると、全キーで `gap ≤ 0` になり `wanted` が空。
**空きタイルに役割が付かず、労働が余っているのに開発が止まる**。しかも役割なしの空きタイルは
雑草の発生源（0.005/日）になる。

**修正**: `mix` を「新規に増やす枚数」ではなく「その日空きタイルに置くもの」として解釈するか、
`gap ≤ 0` でも余った空きタイルに最良レシピを割り当てる。

### I-3. 飼料が二重計上され、家畜が不当に安く評価される

`portfolio.py:98` は `valuation.rank(candidates, obs, remaining_days, committed)` と呼び、
`feed_price` を渡していない。よって `valuation.evaluate` は飼料を**市場価格で金銭課金**する。
一方 `portfolio` は同じ飼料のために**小麦タイルと手数も確保**する。

実測: 羊24日で `/action=$67.4`（金銭課金）vs `$78.1`（自作扱い）。**$10.6/action の過小評価**。

**修正**: `feed_price=0` を渡す（タイルで確保しているので金銭は二重）。

### I-4. 投資層が労働制約を実質的に無視している

`_assign` が `plan_units=self.max_hires + 1` を渡し、`max_hires` は現在20。
よって `action_budget = 21 × 18 = 378` で、25タイルの需要(~88)に対し**制約が一度も binding しない**。

労働は実際安いので方針としては妥当だが、**オペレーション層が捌けない計画を立てても投資層に
フィードバックが返らない**。`self._dropped` は計算しているが誰も読んでいない。

### I-5. `_start_budget` が未着工の運転資金まで先払い計上する

`_input_reserve(roles)` は**まだ建っていない家畜ロール**も含めて飼料を積む。
序盤に「これから作る予定の家畜」の飼料代が運転資金として引かれ、開発予算が過小になる。

### I-6. 土地購入が準備金を残さない

`farm_agent.py:299`: `if owned < due and money > LAND_PRICES[owned]`。
ちょうどの金額で買うと残高0になり、その日の種も飼料も買えない。

### I-7. 意思決定から生産開始まで3日かかるのに、評価は age0 から数えている

家畜は BUILD（`_starts_left` ゲート）→ 翌日 BUY_ANIMAL → PICKUP → PLACE。
`valuation.evaluate` は「今日置いたら」で計算するので、**家畜の価値が2〜3日分過大**。

---

## オペレーション層

### O-1. 収穫で空いたタイルがその日のうちに再植付されない ★最重要

ルートは hour 1 に構築され、`roles` はその時点の盤面で確定する。
hour 8 に小麦を収穫してタイルが空いても、**そのタイルは翌日まで放置**される。

小麦は5日サイクルなので、1サイクルあたり1日の空白 = **タイル稼働率の20%損失**。
人参（4日）ならさらに悪く25%。

**修正**: 収穫でタイルが空いたら、その場で `next_op` が PLANT を返せるようにする
（`_recipe_on` が None を返した時点で `mix` から役割を引き当てる）。

### O-2. `_routes_needed` に死んだコードがあり、2つの見積もりが混在 ★

```python
def _routes_needed(self, obs, farm):
    roles, _ = self._assign(...)                       # 副作用で self._fleet を設定
    routes, _ = X.pack_routes(list(roles),
                              lambda p: X.visit_load(roles[p]), ...)  # ← 使われない
    return len(routes)                                  # ← 戻り値も捨てられている
```
`farm_agent.py:367` で `self._routes_needed(obs, farm)` と戻り値を捨てている。
実際に効いているのは `_assign` → `_cut_routes` の副作用だけ。

さらに `pack_routes` は `visit_load`（**レシピ平均**）、`min_fleet` は `service`（**当日の実オペ数**）と
別の尺度を使っている。偶然動いているだけで、読んで意味が通らない。

### O-3. PICKUP の予算と実際が不整合

`route_cost` は `PICKUP_RESERVE = 2` の定数を引く。
一方 `_prefixes` は**品目ごとに1つ**の PICKUP を出す（小麦・肥料・動物なら3手）。
3品目必要なルートは予算を1手超過する。

**修正**: `min_fleet` に渡す `service_of` に、そのルートが必要とする品目数を含める
（またはルート確定後に予算を再検査する）。

### O-4. `min_fleet` は実行されない作業まで見積もる

空きタイルの `service` は `len(ops[0])` = 2（PLANT+WATER）だが、
`next_op` は `_starts_left`（現金）が足りなければ PLANT を拒否する。
**現金がない日は、やらない作業のために人を雇っている**。

### O-5. `hours_left` ガードは対症療法として残っている

`PICKUP_RESERVE` を予算に入れた今、ルートが1日に収まるなら本来不要。
`hours_left < 2 + len(ops[0])` は**必要な植付まで抑制している**可能性がある。

### O-6. `balance()` の分割が到達コストを再評価しない

`[a,b,c,d]` を `[a,b]` と `[c,d]` に割ると、2本目のユニットは倉庫から `c` まで歩く必要がある。
分割後の `route_cost` を検査していないので、**分割した結果どちらも予算超過**になりうる。

### O-7. ルート再構築で PICKUP をやり直す

hour 1（0人→N人）と、雇用が2ターンに割れた場合は hour 2 にも `_assign` が走る。
`_prefix` も作り直されるので、**既に持っている品目をもう一度取りに行く**。

### O-8. `stripes` モードと賞金ルーティングが死蔵

`routing_mode="stripes"` の経路、`routing.prize` / `greedy_insertion` / `solve_exact` は
現在どこからも使われない。バグではないが、`prize` は損失モデルの参照実装として価値があるので
使うか消すかを決めるべき。

---

## 優先順位

| # | 項目 | 影響 | 修正の重さ |
| ---: | :--- | :--- | :--- |
| 1 | **O-1** 収穫後の即再植付 | タイル稼働率 +20〜25% | 中 |
| 2 | **I-1** 既存生産を committed に | 過剰投資の解消 | 小 |
| 3 | **I-2** gap≤0 で開発が止まる | 空きタイルの放置 | 小 |
| 4 | **I-3** 飼料の二重計上 | 家畜 +$10.6/action | 1行 |
| 5 | **O-2** 見積もりの一本化 | 可読性・正しさ | 小 |
| 6 | **O-3** PICKUP 予算の整合 | ルート超過の解消 | 中 |
| 7 | O-4/O-5 | 過剰雇用・過小植付 | 小 |

1〜4 だけで相当効くはず。特に **O-1 と I-1 は独立して大きい**。
