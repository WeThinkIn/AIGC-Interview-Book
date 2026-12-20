# 3743. 循环划分的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximize-cyclic-partition-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3701-3800.md)

在循环数组中划分至多 k 个连续段，使每段最大值减最小值的总和最大。

## 将环形区间的极差转成不相交的端点配对

每段只需选出一个较大值与一个较小值作为端点贡献。按环顺序扫描，记录没有未完成配对、已减去一个值等待加回、已加上一个值等待减去三种状态。枚举切口状态，最后必须回到同一状态。

## 为什么成立

任一划分都能在每段内选出一对极值。反过来，不相交的配对区间扩展到覆盖空隙后，极差只会增大。闭合状态允许一对端点跨越数组首尾，完成次数对应配对数量。

## Python 3 实现

```python
class Solution:
    def maximumScore(self, nums, k):
        n = len(nums)
        k = min(k, n // 2)
        if k == 0:
            return 0
        negative = -(10**30)
        best = 0
        for start in (0, 1, 2):
            flat = [negative] * (k + 1)
            up = flat[:]
            down = flat[:]
            (flat, up, down)[start][0] = 0
            for x in nums:
                for i in range(k, 0, -1):
                    up[i] = max(up[i], flat[i] - x)
                    down[i] = max(down[i], flat[i] + x)
                    flat[i] = max(flat[i], up[i - 1] + x, down[i - 1] - x)
                up[0] = max(up[0], flat[0] - x)
                down[0] = max(down[0], flat[0] + x)
            best = max(best, max((flat, up, down)[start][1:]))
        return best
```

时间为 O(nk)，辅助空间为 O(k)。

## 边界与验证

按已完成配对数从大到小更新，避免同一位置被重复使用。零贡献的单点段可以并入邻段，所以最多需要 ⌊n/2⌋ 对端点。

本地通过 3 组公开输入和 576 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
