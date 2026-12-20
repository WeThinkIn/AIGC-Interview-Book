# 2003. 每棵子树内缺失的最小基因值

[力扣中国站原题](https://leetcode.cn/problems/smallest-missing-genetic-value-in-each-subtree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

对每棵子树求节点值中未出现的最小正整数，所有节点值互不相同。

## 沿值一所在的祖先链增量补入子树

只有包含一的子树才可能得到大于一的答案。从值一所在点逐级向根移动，每次只遍历尚未处理的分支，用标记表记录已出现的值，并推进缺失值指针。

## 为什么成立

祖先链上的子树逐层包含上一次的整棵子树。跳过已处理的那一个孩子后，每个节点恰好加入一次。集合只增不减，最小缺失值也只会向上移动。

## Python 3 实现

```python
class Solution:
    def smallestMissingValueSubtree(self, parents, nums):
        n = len(nums)
        ans = [1] * n
        if 1 not in nums:
            return ans
        children = [[] for _ in nums]
        for i in range(1, n):
            children[parents[i]].append(i)
        seen = bytearray(n + 2)
        v = nums.index(1)
        prev = -1
        missing = 1
        while v >= 0:
            stack = [v]
            while stack:
                x = stack.pop()
                if nums[x] <= n:
                    seen[nums[x]] = 1
                for u in children[x]:
                    if u != prev:
                        stack.append(u)
            while seen[missing]:
                missing += 1
            ans[v] = missing
            prev, v = v, parents[v]
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全树无一时直接返回全一。n 个节点的最小缺失值至多为 n+1，无需标记大于 n 的值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
