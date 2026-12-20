# 1530. 好叶子节点对的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-good-leaf-nodes-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计二叉树中最短路径边数不超过上限的无序叶子对。

## 在最近公共祖先处用距离前缀和配对

后序为每棵子树记录不同深度的叶子数量。合并时，从远到近遍历左侧深度，并累计右侧满足条件的叶子数。

## 为什么成立

每对叶子有唯一最近公共祖先，在它的左右子树中各有一个端点。若左右深度为 i 和 j，则路径长度为 i+j+2，累计允许的右侧前缀即可精确计数。

## Python 3 实现

```python
class Solution:
    def countPairs(self, root, distance):
        if distance < 2:
            return 0
        empty = [0] * distance
        counts = {}
        ans = 0
        stack = [(root, False)]
        while stack:
            x, done = stack.pop()
            if not x.left and not x.right:
                counts[x] = [1] + [0] * (distance - 1)
            elif not done:
                stack.append((x, True))
                if x.left:
                    stack.append((x.left, False))
                if x.right:
                    stack.append((x.right, False))
            else:
                a = counts.pop(x.left) if x.left else empty
                b = counts.pop(x.right) if x.right else empty
                prefix = 0
                for i in range(distance - 2, -1, -1):
                    prefix += b[distance - 2 - i]
                    ans += a[i] * prefix
                counts[x] = [0] + [a[i] + b[i] for i in range(distance - 1)]
        return ans
```

时间为 O(nD)，D 为距离上限，辅助空间为 O(hD)，h 为树高。

## 边界与验证

距离小于二时不存在两个不同叶子满足条件。缺失子树的所有距离计数都是零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树 · 树形 DP

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
