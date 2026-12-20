# 1663. 具有给定数值的最小字符串

[力扣中国站原题](https://leetcode.cn/problems/smallest-string-with-a-given-numeric-value/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

小写字母从一到二十六计分，构造长度 n、总分 k 的字典序最小字符串。

## 将额外分值尽量集中到最右端

先把所有位置视作 a，每个位置还能增加二十五分。用额外分除以二十五得到尾部 z 的数量及前一位要增加的分值。

## 为什么成立

若左侧位置还有多余分数，而右侧尚未到 z，向右转移一分会严格减小字典序。最优方案因此由若干 a、至多一个中间字母以及末端的 z 组成。

## Python 3 实现

```python
class Solution:
    def getSmallestString(self, n, k):
        q, r = divmod(k - n, 25)
        return "a" * (n - q - int(r > 0)) + (chr(97 + r) if r else "") + "z" * q
```

时间为 O(n)，辅助空间为 O(n)，含字符串构造。

## 边界与验证

余数为零时不插入中间字符。分数最小或最大时分别为整串 a 或整串 z。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
