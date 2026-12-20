# 2458. 移除子树后的二叉树高度

[力扣中国站原题](https://leetcode.cn/problems/height-of-binary-tree-after-subtree-removal-queries/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对多个彼此独立的查询，求原二叉树删除指定节点整棵子树之后的高度。

## 把子树变成连续区间，查询其余节点的最大深度

用入栈和退出标记做深度优先遍历，记录每个值对应的子树起止下标。按访问顺序为深度数组计算前缀最大值和后缀最大值。

## 为什么成立

一棵子树在先序遍历中恰好占据一段连续位置。删掉它不会改变其余节点到根的距离，剩余最大深度就是该段左边和右边各自的最大值再取较大者。

## Python 3 实现

```python
class Solution:
    def treeQueries(self, root, queries):
        enter = {}
        leave = {}
        depths = []
        stack = [(root, 0)]
        while stack:
            node, d = stack.pop()
            if d < 0:
                leave[node.val] = len(depths)
                continue
            enter[node.val] = len(depths)
            depths.append(d)
            stack.append((node, -1))
            if node.right:
                stack.append((node.right, d + 1))
            if node.left:
                stack.append((node.left, d + 1))
        n = len(depths)
        prefix = [0] * (n + 1)
        suffix = [0] * (n + 1)
        for i, x in enumerate(depths):
            prefix[i + 1] = max(prefix[i], x)
        for i in range(n - 1, -1, -1):
            suffix[i] = max(suffix[i + 1], depths[i])
        return [max(prefix[enter[x]], suffix[leave[x]]) for x in queries]
```

时间为 O(n + q)，辅助空间为 O(n)，不计输出。

## 边界与验证

高度按边数计算，根深度为零。查询从不删除根，且不改动原树，连续查询始终彼此独立。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
