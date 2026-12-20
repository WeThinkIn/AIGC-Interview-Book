# 1569. 将子数组重新排列得到同一个二叉搜索树的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-reorder-array-to-get-same-bst/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计对给定排列重新排序后仍构成同一棵搜索树的不同方案，排除原序列。

## 用插入时间建笛卡尔树并计数交错次序

按键值升序扫描，以原插入时间为优先级建立小根笛卡尔树。逆插入顺序求子树大小，为每个节点乘上交错放置左右子树插入序列的方案数。

## 为什么成立

每个键区间里最先插入的元素就是对应子树的根，因此这棵笛卡尔树与搜索树相同。根先插入后，左右子序列互不影响，保持各自内部相对次序任意穿插都合法。

## Python 3 实现

```python
from math import comb


class Solution:
    def numOfWays(self, nums):
        mod = 1000000007
        n = len(nums)
        rank = [0] * (n + 1)
        for i, x in enumerate(nums):
            rank[x] = i
        stack = []
        left = [0] * (n + 1)
        right = [0] * (n + 1)
        for x in range(1, n + 1):
            while stack and rank[stack[-1]] > rank[x]:
                left[x] = stack.pop()
            if stack:
                right[stack[-1]] = x
            stack.append(x)
        size = [0] * (n + 1)
        ans = 1
        for x in reversed(nums):
            a, b = size[left[x]], size[right[x]]
            size[x] = a + b + 1
            ans = ans * comb(a + b, a) % mod
        return (ans - 1) % mod
```

时间为 O(n) 次栈操作和 O(n) 次组合数计算，组合数另有大整数开销，辅助空间为 O(n)。

## 边界与验证

题目保证键是从一到 n 的排列，零可用作空节点。最后减一排除不变排列。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 并查集 · 二叉搜索树 · 记忆化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
