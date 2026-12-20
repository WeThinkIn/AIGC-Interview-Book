# 1625. 执行操作后字典序最小的字符串

[力扣中国站原题](https://leetcode.cn/problems/lexicographically-smallest-string-after-applying-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

对偶长数字串反复执行奇下标统一加数取模和循环右移，求最小可达字符串。

## 枚举可达旋转并直接最小化奇偶位

可达旋转量是 gcd(n,b) 的倍数。数字的可加偏移是 gcd(a,10) 的倍数。若旋转步长为奇数，两种奇偶位都可独立加数，否则只改奇位。每组直接让其第一位达到可行最小值。

## 为什么成立

任意操作序列可归为一次净旋转和按下标奇偶分组的统一偏移。奇步旋转时先转再加再转回即可单独作用于偶位。每一组的首字符一旦最小，模十偏移也唯一确定，因此无需尝试更大的首位。

## Python 3 实现

```python
from math import gcd


class Solution:
    def findLexSmallestString(self, s, a, b):
        n = len(s)
        step = gcd(a, 10)
        turn = gcd(n, b)
        best = s
        for shift in range(0, n, turn):
            row = s[shift:] + s[:shift]
            even = (-int(row[0])) % 10 if b % 2 else 0
            odd = (-int(row[1])) % 10
            even = (even + step - 1) // step * step
            odd = (odd + step - 1) // step * step
            trial = "".join(
                str((int(x) + (odd if i % 2 else even)) % 10) for i, x in enumerate(row)
            )
            if trial < best:
                best = trial
        return best
```

时间为 O(n²/gcd(n,b))，辅助空间为 O(n)。

## 边界与验证

偶数步长始终保持下标奇偶。字符串保留前导零，比较时按同长度的字典序处理。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
