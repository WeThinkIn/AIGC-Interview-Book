# 2048. 下一个更大的数值平衡数

[力扣中国站原题](https://leetcode.cn/problems/next-greater-numerically-balanced-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求严格大于给定数的最小整数，要求每个出现的数码 d 都恰好出现 d 次。

## 枚举合法数位频次并构造严格后继

按位数递增枚举拆成不同正整数的方式，每个部分 d 代表 d 个数码 d。在同位数下尽量保留原前缀，试着用最小可用的大数码提高一位，再按升序填完后缀。

## 为什么成立

每个合法数码集合都会对应一种不同部分的分拆。固定集合后，第一处增大的位置越靠右结果越小，固定增大处又应选最小可用更大数码并令后缀最小。比较各集合的最佳候选即可。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def nextBeautifulNumber(self, n):
        @lru_cache(None)
        def generate(remaining, start):
            if not remaining:
                return [()]
            result = []
            for d in range(start, remaining + 1):
                for tail in generate(remaining - d, d + 1):
                    result.append((d,) * d + tail)
            return result

        target = str(n)
        for length in range(len(target), 8):
            best = None
            for digits in generate(length, 1):
                if length > len(target):
                    candidate = "".join(map(str, digits))
                else:
                    avail = list(digits)
                    prefix = ""
                    candidate = None
                    for c in target:
                        x = int(c)
                        j = next((i for i, y in enumerate(avail) if y > x), -1)
                        if j >= 0:
                            candidate = (
                                prefix
                                + str(avail[j])
                                + "".join(map(str, avail[:j] + avail[j + 1 :]))
                            )
                        if x not in avail:
                            break
                        avail.remove(x)
                        prefix += c
                if candidate and (best is None or candidate < best):
                    best = candidate
            if best:
                return int(best)
```

时间为 O(PD²)，D≤7，P 为不同正整数分拆数，辅助空间为 O(PD)。

## 边界与验证

零不可能出现在合法数中。上界为一百万，七位的 1224444 已经足够大，因此至多检查到七位。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 回溯 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
