# 全体設計の再構築（2026-08-18）

この文書は、既存文書、現行コード、固定シードでの実測を突き合わせた、次の改修のための設計基準である。
過去の判断と失敗記録は `01`〜`07` に残し、本書では次の三つを明確に分離する。

1. 変えてはいけない事実
2. 層間で守る契約
3. 実装途中のものと、本番で利用できるもの

## 1. 情報の優先順位

内容が衝突するときは、次の順で判断する。

1. ユーザーからの最新指示
2. 環境との一致を回帰テストで確認した `recipes.py` / `market.py`
3. 本書に記載する層間契約
4. `docs/07_ops_verification.md` の訂正事項
5. `docs/06_requirements.md` の現行要件
6. `docs/01`〜`05` の設計履歴・実験記録

mtime が新しいコードは「最新の実装状態」ではあるが、テストと評価を通過するまでは「採用済み仕様」とはみなさない。
特に `invest_milp.py` とその `FarmAgent` 接続は、現在は投資層改修の実験系である。

## 2. システム境界

```text
Kaggle environment
      │ obs
      ▼
┌──────────────────────────────────────────────────────────────┐
│ FarmAgent（アプリケーション調停）                             │
│ 日次状態、注文枠、計画の保持、各層の呼出順だけを所有する       │
└──────────┬───────────────────────────────┬───────────────────┘
           │                               │
           ▼                               ▼
┌──────────────────────┐       ┌──────────────────────────────┐
│ 事実層               │       │ 市場実行層                   │
│ recipes / market     │       │ 調達・雇用・土地・販売       │
└──────────┬───────────┘       └──────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│ 投資層                                                       │
│ production: valuation + portfolio（greedy）                  │
│ experimental: invest_milp（時系列MPC候補）                   │
└──────────┬───────────────────────────────────────────────────┘
           │ InvestmentPlan / 現状は mix
           ▼
┌──────────────────────────────────────────────────────────────┐
│ オペレーション層                                             │
│ operations: 配置、当日タスク、ルート、必要人数               │
│ executor: 盤面状態から次の1 opを実行                         │
└──────────┬───────────────────────────────────────────────────┘
           │ actions
           ▼
Kaggle environment
```

研究・比較用で本番経路に接続されていないもの:

- `lp_plan.py`: 空農場から30日全体を解く旧戦略LP
- `routing.py`: prize-aware routing の実験実装
- `agent.py`: 旧 `EggEngine` ベースライン
- `evaluate.py` / `simharness.py`: ローカル評価・レシピ検証

## 3. 層ごとの責務と禁止事項

### 3.1 事実層

`recipes.py` は各レシピの物理係数、`market.py` は価格・累積売買曲線の唯一の真実である。

入力:

- 環境で検証した作物・家畜パラメータ
- 市場在庫

出力:

- 日齢ごとの op、産出、占有、初期費用
- 価格、限界収入、限界購入費

禁止:

- 評価結果に合わせて係数を経験的に補正する
- 投資・経路・販売方針をこの層へ持ち込む

今後、家畜の主製品と肥料を同時に価値評価するため、物理レシピは単一 `product` ではなく
`outputs[product][age]` を表せる形へ拡張する必要がある。環境キーと戦略上のレシピvariant IDも分離する。

### 3.2 投資層

責務は「day 30 の現金を最大化するために、何を、いつ、何枚開始するか」である。
現行の数理最適化では土地解放日程は外生固定であり、利用可能土地 `A[t]` と支払 `LandCost[t]` を
投資層へ渡す。土地購入そのものを意思決定変数にはしない。

知ってよいもの:

- 現在日と残り期間
- 現在現金と、販売可能時刻を含む確定キャッシュフロー
- 現在の空きタイルと、既存資産による将来占有
- 既存資産の将来産出
- 市場の現在状態と、明示された市場予測
- 種・家畜・飼料・肥料・土地の金銭コスト

知ってはいけないもの:

- 座標
- ルート
- 移動距離
- ユニット人数
- オペレーション能力に合わせた投資量の切り下げ

オペレーションが計画を完遂できない場合は、投資計画を暗黙に縮小せずオペレーションまたは調達の欠陥として扱う。
`spare_tiles` によるcapacity throttleは撤回済みであり、再導入しない。

### 3.3 オペレーション層

責務は、投資層が決めた開始量と既存資産から、当日必要な全作業を落とさず実行することである。

入力:

- `roles: position -> recipe`
- 盤面状態
- 実在するユニット数

出力:

- 座標への新規配置
- 当日の厳密なタスク集合
- 必要人数
- 各ユニットのルートと必要携行品

禁止:

- 価格や期待利益を理由に支払済み資産の作業を落とす
- 現金不足を理由に投資計画を再解釈する
- 推定作業数を「厳密」と呼ぶ

現在の `operations.py` は、当日opとroute costは状態から算出するが、解法自体は蛇行順first-fit、平準化、
2-optのヒューリスティックであり、大域最適化ではない。

### 3.4 市場実行層

調達、雇用、土地、販売は同じ「1ターン10注文」の枠と同じ現金を使う。
この層は次を一つの台帳で扱う。

- 注文が反映される時刻
- 収穫がshedへ入る時刻
- 売却可能になる時刻
- 入力予約を除いた販売可能数量
- 注文前後の現金
- 携行中、shed内、seed在庫の全資材

資材不足は投資層へ返さず、調達側で解決する。注文を発行できない場合は、黙って作業を飛ばさず明示的な不整合として記録する。

### 3.5 FarmAgent

`FarmAgent` は方針を持つ巨大な層ではなく、日次トランザクションを調停するアプリケーションサービスとする。

所有してよい状態:

- 当日の `InvestmentPlan`
- その計画から作った `roles` と調達要求
- 雇用反映後のroutesと進捗
- 既に発行した注文

禁止:

- 同じ状態スナップショットに対する投資問題の多重求解
- 調達後に別の投資計画へ無言で差し替える
- 投資、オペ、販売の異なる現金定義を併存させる

## 4. 目標となる層間契約

現行の `mix: {recipe_key: count}` は最小限の契約として維持できるが、時系列投資へ進むには次の形が必要である。

```python
InvestmentSnapshot(
    day,
    cash_ledger,
    market_state,
    free_capacity_by_day,
    standing_occupancy_by_day,
    standing_outputs_by_product_and_day,
)

InvestmentPlan(
    snapshot_id,
    starts_today,
    future_starts,          # 翌日以降は助言。再計画時のcommitment基準にも使う
    fixed_land_capacity,
    fixed_land_cost,
    initial_outlay,
    operating_cash_by_day,
    expected_outputs,
    objective_value,
    solver_status,
)
```

必要な不変条件:

1. `starts_today` の合計は今日実際に利用可能な空きタイル以下。
2. 現金残高は、売却ラグ、入力費、土地費を含めて全日非負。
3. 土地は外生fixed policyの支払日にだけ容量へ加わる。
4. 主製品と副産物は商品別の同じ市場曲線へ合流する。
5. 同じ環境keyを持つvariantも一意に識別できる。
6. `Optimal` 以外を実行可能計画として黙って採用しない。
7. 未来計画があるのに今日だけ空になる対称解は、第一段階のcommitmentまたは早期開始の辞書式目的で除く。
8. 一度選んだ日次Planを、調達、配置、実行まで同じ `snapshot_id` で追跡する。

## 5. 現在の実行フロー

実コードは次の順で動く。

```text
hour 0
  reset
  投資・配置・ルート算出
  資材、土地、残枠でHIRE
  全ユニットPASS

hour 1
  投資・配置・ルート再算出
  残HIRE、売却、資材
  全ユニットPASS

hour 2
  最終人数で投資・配置・ルート再算出
  PICKUP後に作業開始

hour 2..23
  routeを掃引し、executor.next_opを実行
```

さらにhour 0と1では `_routes_needed()` が `_assign()` を再度呼ぶため、MILP選択時は最大5 solve/日になる。
目標フローは次である。

```text
1. 観測から PlanningSnapshot を1回作る
2. そのsnapshotに対して InvestmentPlan を1回だけ確定する
3. Planから土地・資材・雇用の注文を優先度付きで発行する
4. 注文反映後、同じPlanのままroles/routesだけ再構築する
5. 作業を実行し、未実行taskと資材不足を記録する
6. 翌日のsnapshotへ実現値を引き継ぐ
```

土地購入で当日capacityが変わる場合は、購入前後を別snapshotとして明示する。投資問題を暗黙に何度も解く方法には戻さない。

## 6. 投資実装の現在地

### 6.1 production: greedy

`valuation.py` と `portfolio.py` が既定経路である。

- 既存産出を `committed` として限界収入に反映
- 現金とタイルの希少度で1枚ずつ再ランキング
- 1サイクル目費用を流動性に利用
- ルート・人数・移動を入力に取らない

完全な時系列計画ではないが、ソルバ依存がなく提出可能で、現在の比較基準である。

### 6.2 experimental: time-indexed MILP

`invest_milp.py` は `x[project, start_day]` を整数変数とし、将来の土地容量、現金残高、収穫価値を扱う。
現在は `FarmAgent(investor="milp")` の明示指定時だけ利用する。既定へ切り替えてはならない。

実装済み:

- Recipeに依存しない `InvestmentProject`（日齢別占有、開始費、運転費、複数収穫物）
- 全日の土地畳み込み制約と非負現金残高
- 外生fixed landの容量・支払系列
- 既存タイルの将来占有、収入、飼料・肥料支出
- 主製品と肥料副産物の同時評価
- 収穫翌朝の現金化と、最終売却後のterminal inventoryゼロ評価
- 第一目的を固定した早期開始tie-break（rolling deferral対策）
- 1/200ドルtickと総遅延上界を使う、厳密な単段辞書式目的
- `v_hat`を次の200個だけに適用するsales trust region
- solver statusを持つ `InvestmentPlan` と、非最適時の明示fallback
- 同じ日には一度だけsolveし、調達・配置まで同じ `starts_today` を保持
- `sales.py` の不変な `SalesValueTable` による経済価値と現金化価値の分離

モデルは次である。`c[i,tau]` は開始費と日齢別の確定運転費を含む。

```text
max  Σ(i,s,k,tau) v_hat[k,s+tau] q[i,k,tau] x[i,s]
     - Σ(i,s,tau) c[i,tau] x[i,s]

O[t] + Σ(i,s<=t) a[i,t-s] x[i,s] <= A[t]

B[t] = B[t-1] + ExistingCashIn[t] + PlannedCashIn[t]
                  - ExistingCashOut[t] - LandCost[t]
                  - Σ(i,s<=t) c[i,t-s] x[i,s]
B[t] >= 0
```

`CashIn` は収入なので符号は加算である。販売層は収穫日ごとに、目的用の `economic_value` と、
流動性用の保守的な `cash_value / cash_realization_day` を渡す。投資層は市場価格式をimportしない。

本番化を阻む残課題:

| 優先 | 不整合 | 必要な修正 |
| :--- | :--- | :--- |
| P0 | `v_hat`と早期現金化の同時実現性が未保証 | 同じ販売解から限界価値と実行可能cash系列を生成 |
| P0 | 単一200個ブロックでは曲線全体を表せない | 凹PWLまたは販売双対価格の反復 |
| P0 | 実行時間の余裕が小さい | solver warm start/モデル縮約、複数seedで最大値検証 |
| P0 | PuLP/HiGHSが提出環境で非保証 | optional dependencyを維持し、実行方式を別途決める |
| P1 | 単一cash値では複数の売却期限を表現できない | 固定販売cash-flowか販売subproblemを契約化 |
| P1 | 空PASTUREが翌日COWへ変わる | 構造物に計画project IDを保持 |
| P1 | 固定土地ありseed 0でgreedy未満 | sales signalとPlan→実行差分を日次照合 |

暫定 `from_market` は、既存の確定産出量の先から200個分の平均累積収入を `v_hat`、
そのブロック末尾の価格を保守的cash値とし、一回のsolveで新規に評価できる収穫も商品ごとに200個までに制限する。
翌日は確定産出量の先へブロックを移す。これは層間APIと逐次線形化の検証用であり、最終的な販売価値定義ではない。

## 7. 現行コードで確認した契約違反

| 項目 | 現状 | 影響 |
| :--- | :--- | :--- |
| `buy_land=False` | 修正済み | 土地なしfixed policyとして容量系列へ反映 |
| `land_schedule` | 修正済み | `day -> target extra quadrants` を容量・費用・注文で共用 |
| `land_worth_buying` | 呼出元なし | 06で定義した動的購入が死蔵 |
| 現金 | MILPは実在cash開始へ修正、greedyは旧expected cash | 共通Snapshot化は未完了 |
| 空PASTURE | 最初の候補COWに復元 | SHEEP計画が翌日COWへ変質 |
| animal variant | 同じ環境keyを共有 | variantごとの意思決定変数を作れない |
| 副産物 | MILPでは修正済み、greedyは未対応 | production方式間で価値が不一致 |
| 評価構成 | scriptはmax_hires=8、提出既定は20 | ローカル評価が提出物を代表しない |

## 8. 変更の順序

投資層の再構築は次の順で進める。

1. 販売subproblemから、同時に実行可能な `v_hat` とcash-flow系列を定義する。
2. 凹PWLまたは双対価格反復で、基準200個を超える線形外挿をなくす。
3. variant IDを環境keyから分離し、空構造物にも選択projectを保持する。
4. `InvestmentSnapshot` をgreedyにも適用し、現金定義を一本化する。
5. 最大turn時間を1秒未満へ収める。
6. ローカル依存のままgreedyと同一条件で比較する。
7. 固定シード評価で平均、最小値、勝率が基準を上回った場合にだけ提出方式を決める。

オペレーション能力による投資量の切り下げ、販売在庫の恣意的な保持、検証済みレシピ係数の調整は、この順序の途中でも行わない。

## 9. 検証ゲート

変更は次をすべて通過して初めて採用する。

### Unit

- レシピと市場の環境一致
- 商品別生産・入力・売却の保存則
- 売却ラグを含む日次現金残高
- 支払前の土地容量が利用されないこと
- variantが別変数として保持されること
- rolling solveが正当な理由なく開始日を先送りしないこと

### Integration

- 1snapshotにつき投資solveが1回であること
- Planで購入した資材と実行するrolesが一致すること
- 空構造物が計画した家畜種を保持すること
- solverを含まないproduction bundleがimport・完走できること
- solver失敗時の明示的fallback

### Simulation

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
PYTHONPATH=src .venv/bin/python scripts/evaluate_agent.py 20
PYTHONPATH=src .venv/bin/python scripts/build_submission.py
```

比較は同じseed、同じopponent、同じagent設定で行う。平均だけでなく最小値、雑草数、未実行task、
最大turn時間も確認する。既定investorの切替は、このゲートを通過した後だけ行う。

## 10. 2026-08-18時点の判定

- 本番投資方式: greedy
- MILP: 実験中、既定化禁止
- 投資→オペ契約: `mix`、能力feedbackなし
- 販売: 入力予約を除く翌朝一括販売
- 事実層: 変更禁止
- 現行テスト: 121 passed
- production bundle: MILPを遅延importへ隔離後、隔離展開した1episodeを完走

土地なし・pass・seed 0〜2の同条件診断は、greedy平均 `$66,565`、MILP平均 `$64,367`
（差 `$-2,198`）である。seed別には `-12,801 / +6,344 / -137` とまだ不安定である。
固定土地seed 0ではgreedy `$39,129` に対しMILP `$60,475`、最大call約0.92秒だった。
土地なし3 seedの最大callは約0.53秒。比較母数と相手が不足しているため、まだ既定化しない。
次の実装判断は販売価値・cash系列の同時実現可能性を確立することから始める。
