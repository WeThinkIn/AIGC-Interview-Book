# 1936. 新增的最少台阶数

[力扣中国站原题](https://leetcode.cn/problems/add-minimum-number-of-rungs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从地面出发，每次最多向上跨指定距离，求使全部梯级可达至少需增加多少级。

## 独立计算每段台阶间隔需要插入的数量

把地面高度零作为第一个起点。相邻已有高度相差 d 时，增加 (d−1) 整除 dist 个梯级。

## 为什么成立

距离 d 至少分成上取整的 d/dist 段才能跨过，在每个完整步长处添加中间梯级就可达到这个段数。原有各间隔互不重叠，新增数量可直接相加。

## Python 3 实现

```python
class Solution:
    def addRungs(self, rungs, dist):
        prev = ans = 0
        for x in rungs:
            ans += (x - prev - 1) // dist
            prev = x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

距离恰好等于上限时无需增加，整倍数时最后一步已有梯级。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
