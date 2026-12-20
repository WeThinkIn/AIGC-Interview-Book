# 539. 最小时间差

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-difference/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/minimum-time-difference/submissions/764054262/)已核对 116/116 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.6 MB，击败 98.78%。 [查看同语言对比](../../官方判题.md)

求二十四小时钟面上任意两个时刻之间最短的分钟距离。

## 把时间排序后补上跨午夜的一段

统一换算成自零点起的分钟数，排序后比较相邻差，额外比较末时刻到次日首时刻的距离。

## 为什么成立

圆环上任意一条包含其他时刻的弧都能分成更短的相邻间隔，故最小值必在相邻时刻之间。

## Python 3 实现

```python
class Solution:
    def findMinDifference(self, timePoints):
        if len(timePoints) > 1440:
            return 0
        minutes = sorted(int(x[:2]) * 60 + int(x[3:]) for x in timePoints)
        best = 1440 + minutes[0] - minutes[-1]
        for i in range(1, len(minutes)):
            delta = minutes[i] - minutes[i - 1]
            if delta < best:
                best = delta
        return best
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

一天只有 1440 个不同的分钟点，输入更多时一定存在重复，可直接返回零。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
