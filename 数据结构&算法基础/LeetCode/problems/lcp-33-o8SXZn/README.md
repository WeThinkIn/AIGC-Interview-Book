# LCP 33. 蓄水

[力扣中国站原题](https://leetcode.cn/problems/o8SXZn/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每次可将一个桶容量加一，或让所有桶同时向各自水缸倒水，求满足所有需求的最少操作数。

## 枚举统一蓄水次数反算升级量

枚举倒水轮数 t。每个桶的最终容量至少是对应需求除以 t 后向上取整，容量不足的差值就是升级数。若部分代价已无法改善答案，提前结束。

## 为什么成立

把所有升级提前不会减少任意一轮的水量。固定轮数后各桶的容量下界互相独立，逐桶补足恰好达到该轮数的最优代价。

## Python 3 实现

```python
class Solution:
    def storeWater(self, bucket, vat):
        highest = max(vat)
        if highest == 0:
            return 0
        best = highest + sum(x == 0 and need > 0 for x, need in zip(bucket, vat))
        for t in range(1, highest + 1):
            if t >= best:
                break
            cost = t
            for x, need in zip(bucket, vat):
                cost += max(0, (need + t - 1) // t - x)
                if cost >= best:
                    break
            if cost < best:
                best = cost
        return best
```

时间为 O(nV)，V 为最大需求，辅助空间为 O(1)。

## 边界与验证

全部水缸需求为零时不需操作。初始容量为零且需求为正的桶至少要升级一次。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
