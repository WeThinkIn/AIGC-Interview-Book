# 2096. 从二叉树一个节点到另一个节点每一步的方向

[力扣中国站原题](https://leetcode.cn/problems/step-by-step-directions-from-a-binary-tree-node-to-another/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

二叉树的节点值互异，求从起点到终点的最短方向指令串。

## 从两个目标沿父链找到最近公共祖先

显式栈记录各点父节点和从父节点进入时的方向。从起点一路向上存距离，再从终点向上查第一个已记录的祖先，并收集下降方向。

## 为什么成立

树中任意两点的简单路径唯一。终点向上遇到的第一个起点祖先就是最近公共祖先。先按记录距离上行，再将终点回溯方向倒序拼回，得到唯一路径。

## Python 3 实现

```python
class Solution:
    def getDirections(self, root, startValue, destValue):
        parent = {root.val: (None, "")}
        stack = [root]
        while stack and (startValue not in parent or destValue not in parent):
            node = stack.pop()
            if node.left:
                parent[node.left.val] = (node.val, "L")
                stack.append(node.left)
            if node.right:
                parent[node.right.val] = (node.val, "R")
                stack.append(node.right)
        up = {}
        v = startValue
        while v is not None:
            up[v] = len(up)
            v = parent[v][0]
        v = destValue
        down = []
        while v not in up:
            v, d = parent[v]
            down.append(d)
        return "U" * up[v] + "".join(reversed(down))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

起点或终点可为祖先，此时上行段或下行段为空。显式栈适用于十万层长链。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 字符串 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
