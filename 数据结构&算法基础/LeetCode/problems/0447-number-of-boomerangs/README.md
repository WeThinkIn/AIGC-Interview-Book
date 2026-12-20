# 447. 回旋镖的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-boomerangs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/number-of-boomerangs/submissions/764049847/)已核对 32/32 个用例。运行时间 370 ms，击败 **91.67%**，内存 19.2 MB，击败 48.15%。 [查看同语言对比](../../官方判题.md)

统计三个不同点组成的有序三元组，要求后两点到第一点距离相同。

## 固定中心按平方距离统计有序点对

依次以每个点为中心，计算其余点到中心的距离平方。新点与该距离下已有的每个点都能形成两种顺序。

## 为什么成立

若某个距离原有 k 个点，新点恰好增加 2k 个有序点对。按出现次序累加等价于为最终频数 m 计入 m(m−1)。

## Python 3 实现

```python
class Solution:
    def numberOfBoomerangs(self, points):
        ans = 0
        for x, y in points:
            freq = {}
            for a, b in points:
                d = (a - x) ** 2 + (b - y) ** 2
                count = freq.get(d, 0)
                ans += 2 * count
                freq[d] = count + 1
        return ans
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

输入点互异，因此距离零只出现一次，不会产生点对。平方距离避免开方带来的误差。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
