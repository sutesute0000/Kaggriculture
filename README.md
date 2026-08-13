# Kaggriculture strategy agent

Kaggle の [Kaggriculture](https://www.kaggle.com/competitions/kaggriculture)
向けエージェントの開発リポジトリです。

現在は episode `92644257` の `researchstudio.site` プレイヤーが行った
最初の7ターンを確定切片として再現し、そこから相手の生産構成や需要、
ランダムイベントに応じた条件分岐を追加する段階です。

## 現在の実装

- `main.py`: Kaggleへ単体提出できるエージェント
- `routes/`: 7ターン固定切片の機械可読定義
- `docs/`: 戦略要件、システム構成、切片の詳細トレース
- `analysis/`: 対戦ログの特徴量抽出スクリプトと集計結果
- `tests/`: 固定切片と雑草除去処理のテスト
- `competition/`: ゲームルールとローカル実行方法

8ターン目以降の本戦略はまだ `PASS` です。雑草を観測した場合のみ、
その日の残りの固定行動がないユニットを使い、日内に移動と `DIG` が完了する
対象を除去します。間に合わない対象は翌日に持ち越します。

## 検証

`kaggle-environments==1.32.6` で以下を確認済みです。

- 元対局のseedと相手の7手を再生し、7ターン終了時の盤面・市場・在庫が完全一致
- 720ステップを例外なく完走
- 雑草発生率100%の試合で、検出、移動、`DIG`、翌日への持ち越しを確認
- 雑草除去のユニットテスト6件が成功

```bash
python -m unittest -v tests/test_idle_weed_cleanup.py
python tests/run_engine_smoke.py
```

生の対戦ログは容量が大きいためGit管理から除外しています。
