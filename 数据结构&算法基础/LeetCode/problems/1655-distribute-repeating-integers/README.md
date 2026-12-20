# 1655. 分配重复整数

[力扣中国站原题](https://leetcode.cn/problems/distribute-repeating-integers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每名顾客要得到指定数量的相同整数，判断能否满足全部订单。

## 先分配大订单并合并相同库存状态

把不同整数视作一批批同值库存。只保留最大的 m 批，按订单数量从多到少尝试放入同一批库存，剩余容量排序后用于记忆化。

## 为什么成立

最多 m 名顾客只会用到至多 m 批库存，用更大库存替换较小库存不会破坏可行性。相同剩余容量的批次对未来完全等价，交换它们不会创造新解。

## Python 3 实现

```python
from collections import Counter
from functools import lru_cache


class Solution:
    def canDistribute(self, nums, quantity):
        demand = sorted(quantity, reverse=True)
        m = len(demand)
        values = tuple(sorted(Counter(nums).values(), reverse=True)[:m])

        @lru_cache(None)
        def fit(i, bags):
            if i == m:
                return True
            k = demand[i]
            for j, v in enumerate(bags):
                if v < k:
                    break
                if j and v == bags[j - 1]:
                    continue
                left = bags[:j] + bags[j + 1 :] + (v - k,)
                if fit(i + 1, tuple(sorted(left, reverse=True))):
                    return True
                if v == k:
                    break
            return False

        return fit(0, values)
```

时间为 O(m² log(m+1)·S)，S 为实际访问的库存状态数，最坏为指数级，辅助空间为 O(mS)。

## 边界与验证

同一批能分给多人，但一个人的需求不能拆到两批。边界容量等于需求时可刚好用完。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
