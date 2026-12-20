# 1033. 移动石子直到连续

[力扣中国站原题](https://leetcode.cn/problems/moving-stones-until-consecutive/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

三枚石子中每次可将端点移到原两端之间的空位，求形成连续位置的最少和最多步数。

## 根据两端之间的空位数确定上下界

最大步数为外侧两石之间的空位总数。未连续时，若已有相距一或二的一对，可将另一枚端点移到适当位置一步完成。

## 为什么成立

每次移动至少让跨度减少一，逐格向内挪动有空隙的一端即可逐次减少一。一步完成必须保留两枚距离不超过二的石子，否则至少两步，分别放到中间石子两侧即可。

## Python 3 实现

```python
class Solution:
    def numMovesStones(self, a, b, c):
        x, y, z = sorted((a, b, c))
        total = z - x - 2
        if not total:
            return [0, 0]
        return [1 if min(y - x, z - y) <= 2 else 2, total]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

三枚已连续时两种答案都是零。这里允许移动的石子在落地后仍是新端点。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

脑筋急转弯 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
