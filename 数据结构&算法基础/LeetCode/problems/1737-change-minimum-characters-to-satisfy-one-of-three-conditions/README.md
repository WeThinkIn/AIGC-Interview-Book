# 1737. 满足三条件之一需改变的最少字符数

[力扣中国站原题](https://leetcode.cn/problems/change-minimum-characters-to-satisfy-one-of-three-conditions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

修改最少的字符，使两个串之间存在严格字母顺序，或两个串都由同一字母构成。

## 枚举字母分界并维护两侧的字符数量

同一字母方案保留合计频次最多的字符。对严格顺序，枚举小侧所能使用的最大字母，累计两串在该字母及之前的字符数，计算两个方向的修改量。

## 为什么成立

固定分界后，落到错误侧的字符必须改变，且都能一次改到正确侧。任意满足严格顺序的结果都有某个分界，枚举二十五处分界即可覆盖。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minCharacters(self, a, b):
        ca, cb = Counter(a), Counter(b)
        m, n = len(a), len(b)
        ans = m + n - max((ca + cb).values())
        left = right = 0
        for x in "abcdefghijklmnopqrstuvwxy":
            left += ca[x]
            right += cb[x]
            ans = min(ans, m - left + right, n - right + left)
        return ans
```

时间为 O(m+n+Σ)，Σ 为字母表大小，辅助空间为 O(Σ)。

## 边界与验证

小侧最大只能到 y，否则大侧没有字母可用。两个串长度可不同。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
