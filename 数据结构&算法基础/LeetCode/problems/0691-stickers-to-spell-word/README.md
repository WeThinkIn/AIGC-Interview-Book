# 691. 贴纸拼词

[力扣中国站原题](https://leetcode.cn/problems/stickers-to-spell-word/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/stickers-to-spell-word/submissions/764153524/)已核对 102/102 个用例。运行时间 40 ms，击败 **95.95%**，内存 19.8 MB，击败 63.51%。 [查看同语言对比](../../官方判题.md)

可重复使用给定贴纸，求拼出目标串的最少张数。

## 压缩字母需求并优先选择稀缺字母

只保留目标涉及的字符数，去掉被其他贴纸逐项覆盖的贴纸。递归时优先挑可选贴纸最少的未满足字符，仅尝试含它的贴纸。

## 为什么成立

任意最优方案一定有一张贴纸提供所选字符，可以先取这张而不影响剩余贴纸的使用。使用一张时总能拿走尽可能多的有用字符，因而状态只取决于还缺哪些字符。

## Python 3 实现

```python
from collections import Counter
from functools import cache


class Solution:
    def minStickers(self, stickers, target):
        needed = Counter(target)
        letters = list(needed)
        full = tuple(needed[c] for c in letters)
        available = set()
        for w in stickers:
            counts = Counter(w)
            available.add(tuple(min(counts[c], needed[c]) for c in letters))
        available = [
            v
            for v in available
            if not any(
                v != other and all(a <= b for a, b in zip(v, other))
                for other in available
            )
        ]
        by_index = [[v for v in available if v[i]] for i in range(len(letters))]
        if not all(by_index):
            return -1
        order = sorted(range(len(letters)), key=lambda i: len(by_index[i]))

        @cache
        def solve(rem):
            for i in order:
                if rem[i]:
                    return 1 + min(
                        solve(tuple(max(a - b, 0) for a, b in zip(rem, v)))
                        for v in by_index[i]
                    )
            return 0

        return solve(full)
```

时间为 O((m²+Sm)d)，S 为可达需求状态，m 为贴纸数，d 为目标字母种数，辅助空间为 O((S+m)d)。

## 边界与验证

某种需求字符完全没有来源时立即无解。多余字符可以丢弃，因此计数减到零后不再下降。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 记忆化 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
