# LCP 69. Hello LeetCode!

[力扣中国站原题](https://leetcode.cn/problems/rMeRt2/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

从若干单词中逐个取出字母，每次按当时左右两侧剩余字母数的乘积付费，求恰好凑出目标字母集的最少花费。

## 单词内部按位置搜索，单词之间按字母计数合并

先在每个单词内部用掩码记录已取走的位置。当前取字母时，扣除左边和右边已经消失的位置。把不同选法按得到的字母计数合并，再与之前单词的最优费用合并。每种字母占四位，加上偏移后检查最高位便能发现超量。

## 为什么成立

取走同一批位置后，剩余字符串完全确定，保留最便宜的次序即可。不同单词互不影响，因此只需在单词间传递已获得的字母次数。S 为所有不超量的字母计数组合数，m 是最大单词长度。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def Leetcode(self, words):
        target = Counter("helloleetcode")
        unit = {ch: 1 << (4 * i) for i, ch in enumerate(target)}
        wanted = sum(unit[c] * v for c, v in target.items())
        offset = sum((7 - v) * unit[c] for c, v in target.items())
        high = sum(8 * u for u in unit.values())
        inf = 10**9
        dp = {0: 0}

        for word in words:
            length = len(word)
            states = [None] * (1 << length)
            states[0] = (0, 0)
            choices = {0: 0}
            for mask, item in enumerate(states):
                if item is None:
                    continue
                code, cost = item
                if cost < choices.get(code, inf):
                    choices[code] = cost
                rest = length - mask.bit_count()
                for i, ch in enumerate(word):
                    bit = 1 << i
                    if mask & bit or ch not in unit:
                        continue
                    new = code + unit[ch]
                    if (new + offset) & high:
                        continue
                    left = i - (mask & (bit - 1)).bit_count()
                    value = cost + left * (rest - left - 1)
                    end = mask | bit
                    if states[end] is None or value < states[end][1]:
                        states[end] = (new, value)

            nxt = dp.copy()
            del choices[0]
            for add, extra in choices.items():
                for code, cost in dp.items():
                    new = code + add
                    if not (new + offset) & high and cost + extra < nxt.get(new, inf):
                        nxt[new] = cost + extra
            dp = nxt
            if dp.get(wanted) == 0:
                return 0
        return dp.get(wanted, -1)
```

时间为 O(n·(m·2ᵐ + S·2ᵐ))，辅助空间为 O(2ᵐ + S)。

## 边界与验证

不能随手取走无用字母来降低后续代价。目标只要求字母多重集合相同，无需按照目标字符串顺序取。

本地通过 2 组公开输入和 24 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
