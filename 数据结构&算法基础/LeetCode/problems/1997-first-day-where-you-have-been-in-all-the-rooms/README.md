# 1997. 访问完所有房间的第一天

[力扣中国站原题](https://leetcode.cn/problems/first-day-where-you-have-been-in-all-the-rooms/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从零号房间出发，奇数次到访时回到指定房间，偶数次到访时前进，求首次访问完全部房间的日期。

## 复用首次到达较早房间后重走的时间

记录首次到达 i 的日期 d[i]。首次进入后先用一天回到 j=nextVisit[i]，再用 d[i]−d[j] 天回到 i，最后一天进入 i+1。

## 为什么成立

第一次抵达 i 时更小编号的房间都已被访问偶数次，因为只能从偶数次访问向右前进。回到 j 后，重走到 i 之前所涉房间的访问奇偶性与首次经过时相同，所以时间差可以复用。

## Python 3 实现

```python
class Solution:
    def firstDayBeenInAllRooms(self, nextVisit):
        first = [0] * len(nextVisit)
        for i in range(len(nextVisit) - 1):
            first[i + 1] = (2 * first[i] - first[nextVisit[i]] + 2) % 1000000007
        return first[-1]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

回到自身时中间耗时为零，仍需两天进入下一房间。只计算到最后房间的首次访问。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
