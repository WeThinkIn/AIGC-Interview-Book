# 4136. 使数组变为回文数组的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-array-palindromic/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

一次操作会把某个数值的所有出现位置同时换成另一个值。求使数组回文的最少操作次数。

## 把必须相等的数值并在一起

把每一对对称位置的值看作一个相等约束。并查集按数值建点，只在两端当前属于不同集合时合并，并累计合并次数。u 表示参与约束的不同数值个数。

## 为什么成立

一个连通块中所有原值最终都必须相同，包含 k 个不同值的块至少需要 k−1 次合并。任选一个值作代表，把其余值各换一次，刚好达到下界。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums: list[int]) -> int:
        parent, size = {}, {}

        def root(x):
            if x not in parent:
                parent[x], size[x] = x, 1
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        operations = 0
        for i in range(len(nums) // 2):
            a, b = nums[i], nums[-1 - i]
            if a == b:
                continue
            a, b = root(a), root(b)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            operations += 1
        return operations
```

时间为 均摊 O(n α(u))，辅助空间为 O(u)。

## 边界与验证

[1, 1, 2, 2] 中有两对位置不等，但一次全局替换就能满足两对约束。

本地通过 3 组公开输入和 300 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
