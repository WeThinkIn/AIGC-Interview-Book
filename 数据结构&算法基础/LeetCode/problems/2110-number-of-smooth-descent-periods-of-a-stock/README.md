# 2110. 股票平滑下跌阶段的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-smooth-descent-periods-of-a-stock/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

统计所有相邻两天价格恰好下跌一的连续区间，单日也算。

## 累计以每一天结尾的平滑下降段数量

保留以昨日结尾的最长合法段长度。如果今天比昨天低一就延长一位，否则重置为一。将每天的长度加到答案。

## 为什么成立

以当天为终点的合法区间恰好是最长合法段的所有非空后缀，数量等于段长。按终点统计能使各区间恰好计入一次。

## Python 3 实现

```python
class Solution:
    def getDescentPeriods(self, prices):
        length = ans = 0
        prev = 0
        for x in prices:
            length = length + 1 if prev - x == 1 else 1
            ans += length
            prev = x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

价格不变和一次下降多于一都将截断旧段。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 双指针 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
