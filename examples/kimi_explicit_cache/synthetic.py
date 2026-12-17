"""Deterministic synthetic documents. Tokenize through the lab worker before assembly."""

import random

from protocol import digest, require

PHRASES = (
    "雪松",
    "雾灯",
    "青瓷",
    "极光",
    "银杉",
    "海棠",
    "苔原",
    "白鲸",
    "铜铃",
    "紫藤",
)
HEAD = "下面是合成回归测试文档。每项只有一个校验答案。\n"
SECTION_END = "\n"
FILL = (
    "这段背景文字不包含校验答案。一次短途旅行经过山林、河岸和平原。"
    "路上有不同颜色的岩石，午后云层缓缓移动。\n"
)
# Different question prefixes are separately checked after tokenization.
QUESTION_HEADS = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")


def documents(seed):
    rng = random.Random(seed)
    numbers = iter(rng.sample(range(10000000, 100000000), 50))
    docs = {}
    for name in ("A1", "A2", "B1", "B2"):
        docs[name] = [f"{phrase} {next(numbers)}" for phrase in PHRASES]
    for name in ("A1", "B1"):
        edited = list(docs[name])
        edited[5] = f"{PHRASES[5]} {next(numbers)}"
        docs[name + "-edit"] = edited
    return docs


def operand_positions(size, chunk=None):
    spots = [
        32,
        size // 8,
        size // 4,
        size * 3 // 8,
        size // 2,
        size * 5 // 8,
        size * 3 // 4,
        size * 7 // 8,
        size - 144,
        size - 64,
    ]
    if chunk and 256 < chunk < size - 256:
        near = min(range(1, 8), key=lambda i: abs(spots[i] - chunk))
        spots[near] = chunk - 12
        spots.sort()
        spots = [
            position
            for position in spots
            if abs(position - chunk) >= 64 or position == chunk - 12
        ]
        if len(spots) < 10:
            spots.extend(range(chunk + 64, chunk + 64 + 64 * (10 - len(spots)), 64))
            spots.sort()
    return sorted(spots)


def build(doc, answers, size, tokenize, chunk=None):
    filler = tokenize(FILL)
    require(bool(filler), "分词器返回空填充")
    ids = list(tokenize(HEAD))
    section_end = tokenize(SECTION_END)

    def pad_to(target):
        count = target - len(ids) - len(section_end)
        require(count >= 0, f"记录间距不足，目标偏移 {target}")
        repeats = (count + len(filler) - 1) // len(filler)
        ids.extend((filler * repeats)[:count])
        ids.extend(section_end)

    spots = operand_positions(size, chunk)
    for index, (spot, answer) in enumerate(zip(spots, answers), 1):
        pad_to(spot)
        ids.extend(tokenize(f"第{index}项的校验答案是「{answer}」。\n"))
    pad_to(size)
    require(len(ids) == size, "前缀分词长度错误")
    questions = []
    for index, head in enumerate(QUESTION_HEADS, 1):
        start = tokenize(f"{head}。\n")
        end = tokenize(
            f"\n用一行回答第{index}项的完整校验答案。保留原文的空格，不得省略任何数字。\n答案: "
        )
        count = 256 - len(start) - len(end)
        require(count >= 0 and bool(start), "后缀无法填到 256 token")
        pad = (filler * ((count + len(filler) - 1) // len(filler)))[:count]
        questions.append(start + pad + end)
    require(len({ids[0] for ids in questions}) == 10, "后缀首 token 未全部不同")
    return {
        "doc": doc,
        "prefix": ids,
        "questions": questions,
        "positions": spots,
        "prefix_sha256": digest(ids),
        "answers": answers,
    }
