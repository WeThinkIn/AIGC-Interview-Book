# LCP 50. 宝石补给

[力扣中国站原题](https://leetcode.cn/problems/WHnhjV/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每次指定一人将当前宝石数的一半向下取整送给另一人，求操作后最多与最少的数量差。

## 按发生顺序更新赠出与接收数量

每一步先读出赠送者的现有数量，计算本次份额，再分别扣减和增加。全部操作结束后扫描极值。

## 为什么成立

每次转移只改变操作指定的两个位置，更新后的数组就是下一次操作的初始状态。归纳可知最终数组与题设完全一致。

## Python 3 实现

```python
class Solution:
    def giveGem(self, gem, operations):
        for x, y in operations:
            value = gem[x] // 2
            gem[x] -= value
            gem[y] += value
        return max(gem) - min(gem)
```

时间为 O(q+n)，辅助空间为 O(1)。

## 边界与验证

必须在扣减前保存转移数量，不能按最初的数组一次性结算。输入数组会被原地更新。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
