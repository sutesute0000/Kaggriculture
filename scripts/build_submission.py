"""提出物を作る。

    python scripts/build_submission.py

`kaggriculture.py` がそのまま提出物なので、このスクリプトがすることは
`submission.tar.gz` に `main.py` として詰めることと、clean な一時ディレクトリに
展開して 1 エピソード実際に流し、自分で読み込めないアーカイブを上げないよう
確かめることだけ。

かつてはここでモジュールを連結していた。いまはソースが最初から 1 ファイルなので、
ビルドが原形を変えることはない -- 走らせて確かめているのは、提出サンドボックスに
`kagg` パッケージも `__file__` も無い状態で読み込めるか、その一点。
"""

import pathlib
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "kaggriculture.py"
OUT = ROOT / "submission.tar.gz"


def build():
    with tarfile.open(OUT, "w:gz") as tar:
        tar.add(SOURCE, arcname="main.py")
    return OUT


def verify(archive):
    """展開して 1 エピソード流す。"""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        names = [p.name for p in pathlib.Path(tmp).iterdir()]
        if names != ["main.py"]:
            print(f"アーカイブは main.py 一枚であるべきだが {names}")
            return False
        check = (
            "from kaggle_environments import make\n"
            "env = make('kaggriculture', configuration={'seed': 0}, debug=True)\n"
            "env.run(['%s/main.py', 'starter'])\n"
            "final = env.steps[-1]\n"
            "print('status', [s.status for s in final])\n"
            "print('money', [s.observation['farms'][i]['money'] "
            "for i, s in enumerate(final)])\n" % tmp
        )
        result = subprocess.run([sys.executable, "-c", check],
                                capture_output=True, text=True, cwd=tmp)
        print(result.stdout.strip() or result.stderr.strip()[-2000:])
        return result.returncode == 0 and "DONE" in result.stdout


if __name__ == "__main__":
    lines = len(SOURCE.read_text().splitlines())
    archive = build()
    print(f"{SOURCE.name}: {lines:,} 行 / {SOURCE.stat().st_size:,} bytes")
    print(f"{archive.name}: {archive.stat().st_size:,} bytes")
    print("アーカイブから 1 エピソード流して検証...")
    ok = verify(archive)
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
