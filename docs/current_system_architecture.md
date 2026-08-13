# 現行提出システム

対象: [`main.py`](../main.py)

## 1. 全体像

現在の提出ファイルは、次の3要素だけで構成する。

1. `researchstudio.site` の確定7ターンprefix
2. 第8ターン以降の条件分岐を追加する `branch_action()`
3. 固定作業を妨げないidle-unit雑草除去

公開対戦テープの圧縮payload、旧経路群、市場売却制御などは含まない。

```text
Observation
    │
    ├─ turn 1..7 ──> PREFIX_ACTIONS
    │
    └─ turn 8..  ──> branch_action（現在はPASS）
                         │
                         v
                 idle weed cleanup
                         │
                         v
                      Action
```

## 2. 固定prefix

`PREFIX_ACTIONS[0:7]` はepisode 92644257、`researchstudio.site`のreplay steps 1〜7と完全一致する。

SHA-256:

`dd584d77b9e69e7eb4f93b9e514d895740f72b9ed2f48145e1eb29dc18e1085c`

詳細は [`researchstudio_92644257_prefix7_trace.md`](researchstudio_92644257_prefix7_trace.md) を参照。

## 3. 第8ターン以降

`branch_action(obs, config)` が今後の開発境界である。現在は全unitのPASSを返す。

需要、相手構成、価格などによる分岐は、この関数またはこの関数から呼ぶ小さな関数として追加する。確定prefixは変更しない。

## 4. 雑草処理

`_idle_weed_cleanup()` は観測した雑草をseat別backlogに保持する。

- 現在PASSで、当日の残り固定予定もすべてPASSのunitだけを使う。
- 移動距離とDIG 1回が当日残りターンに収まる場合だけ割り当てる。
- 複数雑草では担当を日内で固定する。
- 当日中に間に合わない雑草は翌日へ持ち越す。
- 本来のprefix actionを雑草除去で上書きしない。

## 5. Kaggleエントリーポイント

Kaggleが呼び出す関数は `agent(obs, config=None)` である。

外部ファイルや外部パッケージには依存しない。提出対象はリポジトリ直下の `main.py` だけである。
