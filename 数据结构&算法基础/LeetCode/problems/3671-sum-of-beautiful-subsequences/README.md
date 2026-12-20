# 3671. 子序列美丽值求和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-beautiful-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

对每个非空严格递增子序列计算其最大公约数，求所有这些数的和并取模。

## 用欧拉函数将最大公约数拆成各公因数的贡献

利用恒等式 g=∑φ(d)，其中 d 遍历 g 的所有因数。对每个公因数 d，统计只由其倍数组成的严格递增子序列。用以 x/d 为坐标的树状数组保存末值计数。

## 为什么成立

一个子序列恰好被它的所有公因数统计，欧拉函数权重之和就是其最大公约数。按原顺序加入 x，查询比 x 小的末值并加一，分别覆盖延长旧序列和单独选择 x。

## Python 3 实现

```python
class Solution:
    def totalBeauty(self, nums):
        mod = 1_000_000_007
        limit = max(nums)
        phi = list(range(limit + 1))
        for p in range(2, limit + 1):
            if phi[p] == p:
                for j in range(p, limit + 1, p):
                    phi[j] -= phi[j] // p
        groups = {}
        for x in nums:
            groups.setdefault(x, [])
        for d in range(1, limit + 1):
            for x in range(d, limit + 1, d):
                if x in groups:
                    groups[x].append(d)
        trees = {}
        answer = 0
        for x in nums:
            for d in groups[x]:
                if d not in trees:
                    trees[d] = [0] * (limit // d + 1)
                tree = trees[d]
                j = x // d - 1
                count = 1
                while j:
                    count += tree[j]
                    j -= j & -j
                count %= mod
                answer = (answer + phi[d] * count) % mod
                j = x // d
                while j < len(tree):
                    tree[j] = (tree[j] + count) % mod
                    j += j & -j
        return answer
```

时间为 O(M log M+∑τ(x) log M)，辅助空间为 O(M log M)。

## 边界与验证

树状数组只查到 x/d−1，重复值不能接在一起。M 为最大值，τ(x) 为因数个数，各数组按 M/d 分配。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 数组 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
