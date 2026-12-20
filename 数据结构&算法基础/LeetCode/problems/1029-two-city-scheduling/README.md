# 1029. 两地调度

[力扣中国站原题](https://leetcode.cn/problems/two-city-scheduling/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将偶数名候选人均分到两个城市，求所有人的最低交通费用。

## 按改去另一城市的费用差排序

先暂按所有人去第二个城市计算，再选出改派至第一个城市时差价最小的一半人。

## 为什么成立

改派某人只会令总费用变化该人的两个报价之差，人数固定时最小的若干差价之和最低。

## Python 3 实现

```python
class Solution:
    def twoCitySchedCost(self, costs):
        delta = []
        total = 0
        for a, b in costs:
            total += b
            delta.append(a - b)
        delta.sort()
        return total + sum(delta[: len(costs) // 2])
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

负差价表示改派后省钱。两人差价相等时任选其一都不影响最低费用。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 匈牙利算法 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
