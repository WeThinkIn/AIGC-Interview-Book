# 1906. 查询差绝对值的最小值

[力扣中国站原题](https://leetcode.cn/problems/minimum-absolute-difference-queries/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

查询数组区间内两个不同数值之间的最小绝对差，只有一种值时返回负一。

## 用线段树合并小值域位集，再检测最短平移距离

每个值对应一个二进制位，线段树内部节点对左右位集取并。取得查询区间中的所有值后，从一开始右移位集，第一次与原位集有交就是最小差。

## 为什么成立

位集按位或能完整去重并保留区间内全部值。右移 d 后仍有相同位置为一，当且仅当恰有两个原值相差 d，按升序试探所得第一项就是最小正差。

## Python 3 实现

```python
class Solution:
    def minDifference(self, nums, queries):
        n = len(nums)
        tree = [0] * n + [1 << x for x in nums]
        for i in range(n - 1, 0, -1):
            tree[i] = tree[2 * i] | tree[2 * i + 1]
        ans = []
        for l, r in queries:
            l += n
            r += n + 1
            mask = 0
            while l < r:
                if l & 1:
                    mask |= tree[l]
                    l += 1
                if r & 1:
                    r -= 1
                    mask |= tree[r]
                l //= 2
                r //= 2
            if not mask & (mask - 1):
                ans.append(-1)
                continue
            gap = 1
            while not mask & (mask >> gap):
                gap += 1
            ans.append(gap)
        return ans
```

时间为 O(n+q(log n+U))，U=100，按定长位集计算，辅助空间为 O(n)，不计输出。

## 边界与验证

下标右端包含在查询中，所以内部改成开区间时加一。重复数值不会产生零差。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
