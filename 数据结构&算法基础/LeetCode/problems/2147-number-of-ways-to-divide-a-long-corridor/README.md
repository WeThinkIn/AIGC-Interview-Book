# 2147. 分隔长廊的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-divide-a-long-corridor/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

走廊两端已经封闭，求增设隔板使每段恰好有两个座位的方案数。

## 相邻座位对之间的分隔位置相乘

从左到右数座位，保存上一对的第二个座位位置。每遇到新一对的首座，就把它与上对末座的距离乘入答案。

## 为什么成立

按出现顺序每两个座位必须在同一段。相邻两对之间必须且只能放一块隔板，可放的缝隙数等于相邻边界座位的距离。各区间独立，故可用乘法。

## Python 3 实现

```python
class Solution:
    def numberOfWays(self, corridor):
        seats = 0
        ans = 1
        last = -1
        for i, c in enumerate(corridor):
            if c == "S":
                seats += 1
                if seats % 2 == 0:
                    last = i
                elif seats > 1:
                    ans = ans * (i - last) % 1000000007
        return ans if seats and seats % 2 == 0 else 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有座位或座位总数为奇数时无解。只有一对时无需新增隔板，算一种方案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
