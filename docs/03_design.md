# 現行設計と拡張ポイント

実装されている処理の詳細と、手を入れられる領域の一覧。
数値は 20シード × 対戦相手3種 = 60エピソードの実測。

現状: **FarmAgent 平均 $56,553 / 勝率100%**（固定戦略の EggEngine は $15,922）

---

## 1. モジュール構成とデータフロー

```
recipes.py ──┐                        検証済みの物理法則
market.py  ──┤                        （環境と完全一致・テストで担保）
             │
             ▼
      valuation.py          「今の価格で、このレシピは1手いくらか」
             │  Valuation(units, revenue, cost, actions, tile_days, feed)
             ▼
      portfolio.py          「制約下で、何を何タイル持つべきか」
             │  {recipe_key: tile_count}
             ▼
      farm_agent._assign    「それを盤面のどこに置き、誰が回るか」
             │  roles: {(x,y): Recipe},  routes: [[(x,y), ...] per unit]
             ▼
      executor.py           「このタイルは今日まだ何を要求しているか」
             │  ["WATER"] / ["PLANT","MELON"] / ["FEED"] / ...
             ▼
      farm_agent._orders    「市場に何を出すか」
             │
             ▼
        {"farmer": op, "hands": [op...], "market": [order...]}
```

**設計原則**: 上2つ（recipes / market）だけが「この競技の事実」を持つ。
それ以外の層はどのレシピが良いかを一切知らない。

---

## 2. 1ターンの処理（実際のコードの流れ）

`FarmAgent.__call__(obs)` が毎ターン呼ばれる。

### hour 0 — 市場のみ、盤面には触らない

```
1. _assign() を呼ぶ（roles を得るため。ルートは捨てる）
2. _reset()  ← 前日の状態を破棄
3. _orders() を返す。farmer/hands はすべて PASS
```

**なぜ何もしないか**: `HIRE` と `BUY_ANIMAL` は farmer のアクションの**後**に処理される。
hour 0 時点では雇用が反映されておらずユニットは1人、倉庫も前日のまま。
ここで計画を立てると1人用のルートになり、hour 1 で7人用に組み直したときに破綻する
（実際にこれでフロックが20日間凍結した。docs/02 §7 参照）。

### hour 1 — 再計画

`self._day != day` または `self._n_units != len(units)` が成立するので:

```
1. _assign(obs, farm, n_units)
     a. _open_tiles()      解放済みタイルを倉庫距離順に。(4,4) は PICKUP 用に空けておく
     b. _recipe_on()       既に何か載っているタイルはそのレシピを維持（再計画で孤児にしない）
     c. portfolio.target_mix()  空きタイル向けの目標を計算
     d. 目標と現況の差分を、訪問頻度の高い順に倉庫に近い空きタイルへ割当
     e. ルート生成（後述）
2. _progress = [0] * n_units      各ユニットのルート進捗
3. _prefix   = _prefixes(...)     各ユニットが倉庫で受け取るもの
4. _starts_left = _start_budget() 今日の新規開発に使ってよい金額
```

### hour 1〜23 — ルート掃引

各ユニットについて `_unit_action()`:

```
1. _prefix[i] が残っていれば
     倉庫隣接タイル上なら pop して PICKUP を実行
     そうでなければ最寄りの倉庫隣接タイルへ1歩
2. ルートの現在地点 target を見る
     位置が違えば target へ1歩（マンハッタン、差の大きい軸を優先）
     位置が同じなら executor.next_op(tile, recipe, day, inv, seeds, allow_start)
       op があれば実行（PLANT/BUILD なら _starts_left からコストを引く）
       op が None なら _progress[i] += 1 して次の地点へ
3. ルートを終えたら PASS
```

---

## 3. 各層の処理内容

### 3.1 valuation.py — 限界利益の算定

`evaluate(recipe, obs, remaining_days, already_selling)`:

```
horizon   = remaining_days
units     = Σ_{k<horizon} recipe.units(k)          期間内に収穫できる量
actions   = Σ_{k<horizon} recipe.actions(k)        期間内に必要な手数
tile_days = min(occupancy, horizon)  （常設なら horizon）
feed      = horizon - 1  （家畜のみ）

revenue = market.cumulative_revenue(product, units, I0 + already_selling)
cost    = unit_cost + fertilizer_used × 肥料価格 + feed × 小麦価格
```

**重要な点が3つ**:

1. **限界値であること**。`already_selling` は「この計画で既に売ると決めた量」で、
   収入はその先の在庫から見積もる。価格は売るほど下がるので N枚目の価値は1枚目より低い。
   これが無いと貪欲法が1品目に全振りする。
2. **期間で切ること**。day25 に植えたメロンは day10 の収穫日に届かない。
   `remaining_days` が全ての産出を truncate するので、終盤は自動的に短期作物へ寄る。
3. **`units == 0` は候補から外れる**。`rank()` が除外する。

### 3.1b 期間を揃える — サイクル数

`valuation.evaluate` は「1タイルを季節末まで使ったら」で評価する。1回の作付けではない。

```
cycles = max(1, horizon // occupancy)     一時収穫作物のみ。常設は 1
units, actions, cost をサイクル数倍する
upfront = 1サイクル分の費用だけ（2回目以降は途中の収穫で賄える）
```

残22日なら 小麦4回・人参5回・メロン2回・苺1回。これをやらないと、
**5日の小麦と22日の家畜を「1回 対 1回」で比べる**ことになり、短期作物が不当に低く出る。

### 3.2 portfolio.py — 目標ポートフォリオ

`target_mix(obs, tiles_available, n_units, remaining_days, cash)`:

タイルが尽きるまでループし、毎周 `valuation.rank()` を取り直して先頭から詰める。
**毎周ランキングを再計算する**のが要点で、committed が増えると限界利益が下がり、
自然に別のレシピへ切り替わる。

1タイル追加するときのチェック:

| 制約 | 式 |
| :--- | :--- |
| タイル | `used_tiles + new_tiles ≤ tiles_available` |
| 労働 | `used_actions + daily + feed_daily ≤ n_units × 18` |
| 利益 | `v.profit > 0` |
| **流動性** | `v.upfront + upkeep ≤ purse`（今日払う分だけ） |

そして**選択は希少度で重みづけたスコア**で行う:

```
使用率 = 支出/残現金 + 消費タイル/残タイル + 日次負荷/残アクション
score  = profit / 使用率
```

これは多制約ナップサックの標準的なヒューリスティック。**逼迫している資源が自動的に分母を支配する**:

- 現金が薄い → `支出/残現金` が支配 → 安くて速い小麦・人参
- タイルが薄い → `消費タイル/残タイル` が支配 → 羊($176/タイル日)・メロン($129)
- 労働 → 25タイルでは需要88手 対 供給234手 なので**ほぼ0のまま。ランキングを歪めない**

以前は `profit / actions` でランキングしていたが、これは**唯一逼迫しない資源の影価格**だった。
メロン($142/手)だけを買い続けて現金が尽きる挙動はこれが原因。

実測での切り替わり（24タイル・9ユニット・残22日）:

```
cash=$   280: {MELON: 3, WHEAT: 4}
cash=$ 1,000: {MELON: 11, WHEAT: 12}
cash=$ 3,000: {MELON: 12, SHEEP: 1, COW: 1, CARROT: 2, WHEAT: 7, STRAWBERRY: 1}
cash=$10,000: {MELON: 12, SHEEP: 2, COW: 2, STRAWBERRY: 2, CARROT: 1, WHEAT: 5}
```

家畜（初期費用$300-500）が初めて計画に入るようになった。

- `daily = v.actions / v.tile_days` — 労働は日次で拘束するので、生涯手数ではなく日次負荷
- `new_tiles = 1 + (必要な小麦タイルの増分)` — 家畜1体につき飼料タイルも同時に確保
- `upkeep = payback_days(r) × 小麦価格` — **回収までの運転資金**
- `ACTIONS_PER_UNIT_DAY = 18` — 24ターンから移動とPICKUPを引いた実効値

最後に、必要な飼料タイル数を `_feed_tiles_needed(feed_per_day) = ⌈feed / 0.8⌉` で
mix に足す（小麦は 4個/5日 = 0.8個/タイル日）。

**流動性制約が無いと破産する**。メロンは $151/手 で断トツだが10日間無収入。
初期資金 $3,000 を全部メロンに入れると day7 で $0 になり全滅する（実測 $0）。

### 3.3 farm_agent._assign — 配置とルート

**配置**: 既存タイルは現物のレシピを維持。空きタイルにだけ目標との差分を埋める。
差分は `visit_load` の降順にソートしてから倉庫近傍の空きタイルへ入れるので、
訪問頻度の高いレシピ（家畜3.3〜3.5回/日）が倉庫に近く、低いもの（メロン0.9回/日）が外側になる。

**ルート**: `visit_load >= 2` を heavy、それ未満を light に二分し、
負荷比でユニットを配分してから、それぞれ距離順に**交互配分** `tiles[i::n]`。

- heavy/light を分けるのは、1ユニットの1日を均質にするため（家畜と作物が混ざると
  持ち物の要求がばらつく）
- 交互配分なのは、連続チャンクだと近いタイルを1人が全部持ち、遠いユニットが
  開発対象の空きタイルに到達する前に24ターンを使い切るため（実測で悪化）

### 3.4 executor.py — 汎用タイル実行

`next_op(tile, recipe, day, inv, seeds, allow_start)`:

```
1. WEED なら無条件で DIG
2. age = tile_age(tile, day)
     planted_day があればそこから / placed_day があればそこから / 無ければ 0
3. age >= len(recipe.ops) かつ非常設なら
     yield が残っていれば HARVEST、無ければ DIG（タイルを回収）
4. recipe.ops[age] を順に見て、最初の「未達成かつ実行可能」な op を返す
```

達成判定（タイルの状態フラグから読む）:

| op | 達成条件 |
| :--- | :--- |
| PLANT / BUILD_COOP / BUILD_PASTURE | タイルが dict である |
| PLACE | `tile["animal"]` が None でない |
| WATER / FEED / CARE | `watered_today` / `fed_today` / `cared_today` |
| FERTILIZE | `fertilized_until_day >= day` |
| COLLECT_FERTILIZER | `fertilizer_available` が False |
| HARVEST | `yield_units == 0` |

実行可能判定: PLANT は種、PLACE は所持品の動物、FEED は小麦、FERTILIZE は肥料。
足りなければ**その op を飛ばして次を見る**（環境が黙って no-op にするアクションを出さない）。

`allow_start` は age0 の投資 op（PLANT/BUILD）だけを止めるゲート。
`_starts_left`（= 手持ち − 準備金 − 運転資金）がレシピ単価を下回ると新規開発しない。

### 3.5 farm_agent._orders — 市場

ターン内で10件までなので、**hour で分散**している（hour 0 の HIRE 6件が枠を食って
`BUY_ANIMAL` が切り捨てられる事故があったため）。

| hour | 発行するもの |
| ---: | :--- |
| 0 | `HIRE` × (max_hires − hires_today)、売却、種 |
| 1 | 売却、種、`BUY_ANIMAL`（空の構造物の数・現金・回収期間でゲート） |
| 2 | 売却、`BUY_PRODUCT`（飼料/肥料の不足分。所持品も勘定に入れる） |
| 全 | 売却、`BUY_LAND`（現状 `buy_land=False`） |

売却は「倉庫にあるもののうち、入力として予約していない分すべて」。
価格が $1 のものは売らない（在庫に加算されず床が下がらないため無駄）。

---

## 4. モデル化されている制約 / されていない制約

| 制約 | 状態 |
| :--- | :--- |
| タイル数（区画解放） | ✅ portfolio + layout |
| 労働（24ターン × ユニット数） | ✅ `ACTIONS_PER_UNIT_DAY=18` の近似 |
| 現金（残高非負） | ✅ 流動性制約 + `_starts_left` |
| 回収期間 | ✅ `upkeep = payback_days × 飼料価格` |
| 飼料（家畜1体1日1小麦） | ✅ 飼料タイルを同時確保 + 不足分は購入 |
| 市場の価格下落 | ✅ `cumulative_revenue` による限界収入 |
| 倉庫上限100 | ⚠️ 明示的にモデル化していない（毎日売り切るので実質的に回避） |
| 販売の1日遅れ | ⚠️ 暗黙（収穫→翌朝売却の流れになっている） |
| **町需要による価格上昇** | ❌ **未実装** |
| **相手の供給** | ❌ **未実装** |
| 雑草の発生 | ⚠️ 発生後に DIG するだけ（予防なし） |
| 移動距離の厳密計算 | ⚠️ `visit_load` と距離順ソートの近似 |

---

## 5. 手を入れられる領域

期待値の高い順。括弧内は根拠となる実測値。

### 5.1 町需要の先読み（最大の未回収分・推定 +$10k〜）

エピソード終了時の価格を見ると **トマト $399・牛乳 $324・苺 $347**、基準価格の5〜6倍。
町が毎日消費し続けているのに誰も供給していない。

現在の `valuation.evaluate` は `market.cumulative_revenue(product, units, I0 + already_selling)`
で「今の在庫から売る」としか見ていない。実際には収穫は数日後で、それまでに町が在庫を削って
価格が上がる。

**変更箇所**: `valuation.py`
```
現在: revenue = cumulative_revenue(p, units, inv_now + committed)
提案: 収穫日ごとに分けて、その時点の予測在庫で評価
      inv(d) = inv_now + Σ(自分の売却) − Σ(町の消費) − Σ(相手の売却)
```
町の消費レートは `obs["town"]["unlocked_shops"]` から**確定的に計算できる**
（店舗インスタンス × 需要品 × 6個/日、単一商品店は12個/日、町中心は1個/日）。
未開示の店舗（3日ごとに抽選）だけが不確実。

これは docs/01 の Phase 3 そのもの。

### 5.2 販売タイミング（推定 +$3k〜）

現在は「倉庫にあるものは全部即売り」。しかし薄い市場（牛乳39個・羊毛42個・苺32個で半値）では
**1日に流す量を絞る**べき。町が毎日回復させるので、回復レートに合わせて売れば高値を維持できる。

**変更箇所**: `farm_agent._orders` の売却ループ
```
提案: 各商品について「価格が base の X% を下回らない量」だけ売る
      残りは倉庫に残す（ただし倉庫上限100と1日100個の破棄に注意）
```

### 5.3 相手の内生化（推定 +$5k〜、ただしリーダーボード次第）

相手の農場は全タイル可視。`planted_day` と作物種別から**収穫スケジュールを予測できる**。
販売は倉庫上限と腐敗の都合でほぼ即時なので、`s_opp[p,d] ≈ harvest_opp[p,d]` で近似できる。

**変更箇所**: 新規 `opponent.py` → `valuation.evaluate` の `already_selling` に加算
```
forecast_opponent(obs) -> {product: units_by_day}
  相手のタイルを走査し、recipes.py の yield_at で収穫日を逆算
```
メロンと肥料は町需要ゼロの有限プールなので、ここが最も効く。

### 5.4 労働モデルの精緻化（推定 +$2k〜）

`ACTIONS_PER_UNIT_DAY = 18` は定数。実際はレーンごとに 16〜20 と変わる
（docs/02 §4）。また移動距離は配置に依存する。

**変更箇所**: `portfolio.py` の `action_budget`
```
提案: n_units × 18 → Σ_{lane} slots(lane)  で、実際の配置から算出
```
ただし docs/02 §8 の通り、レーン割当の変更は一度失敗している。
**先に1エピソード分の行動ログを取り、移動が何割かを実測すべき**。

### 5.5 土地購入（現在マイナス $41.7k → $33k）

`buy_land=True` にすると悪化する。追加タイルが遠く、掃引が届かない。
5.4 が解決してから再評価する。

### 5.6 LP との接続（設計上の本命だが ROI は不明）

`lp_plan.py` は完成していて 0.2秒で解けるが、**エージェントは使っていない**。
現在の貪欲な `target_mix` は時間軸を持たない（「今日から始めるなら」しか見ない）。
LP は日次の植付計画・雇用・土地購入・キャッシュフローを同時に最適化する。

**必要な作業**: LP を現在の盤面状態から warm start できるようにする
（現状は空の農場を前提にしている）。`actTimeout=1秒` なので hour 0 に1回だけ解く。

### 5.7 その他の小さな改善

| 項目 | 内容 |
| :--- | :--- |
| 肥料回収 | 家畜の `COLLECT_FERTILIZER` は現在レシピから外してある。余った手で日和見的に回収すれば1手$100前後（早期のみ） |
| 日中の倉庫サイクリング | `DROP`(1手) で倉庫枠を空ければ1日100個の上限を超えられる。LP感度分析で約$6,500の価値 |
| 雑草の予防 | 空きタイルは 0.005/日 で雑草化。使わないタイルを作らないだけで減る |
| 収穫の遅延許容 | 一時収穫作物は収穫日を過ぎると2ターンごとに1個減る。1日遅れなら許容できる場合がある |
| `_open_tiles` の (4,4) 除外 | PICKUP 用に空けているが、ユニットは同じマスに重なれるので不要かもしれない |

---

## 6. 変更するときの手順

1. `PYTHONPATH=src .venv/bin/python -m pytest tests/ -q`（73件）が緑であることを確認
2. 変更する
3. `PYTHONPATH=src .venv/bin/python scripts/evaluate_agent.py 20` で **OVERALL mean** を比較
4. 悪化したら戻す。docs/02 §8 に「試して失敗したこと」を追記する

シードは固定なので2回の実行は比較可能。エピソードの乱数は
「店舗抽選（3日ごと）」と「雑草発生」だけで、どちらも収入を大きく振るため、
シードを揃えない比較は意味がない。
