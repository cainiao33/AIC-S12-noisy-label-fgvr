#!/usr/bin/env python3
"""重新生成 data/class_names.json(S12 类别编号表)。

赛题的 500 个类别即目录编号 "0000".."0499",该文件只是这张编号表,
不含任何数据集语义信息,可随时重新生成:

    python scripts/make_class_names.py            # 输出到 data/class_names.json
    python scripts/make_class_names.py --output /tmp/class_names.json
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-classes", type=int, default=500,
                        help="类别数,默认 500(S12 规格)")
    parser.add_argument("--output", default="data/class_names.json",
                        help="输出路径,默认 data/class_names.json")
    args = parser.parse_args()

    names = [f"{i:04d}" for i in range(args.num_classes)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # indent=2 + 尾换行:与参赛包内 data/class_names.json 逐字节一致
    out.write_text(json.dumps(names, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(names)} class ids -> {out}")


if __name__ == "__main__":
    main()
