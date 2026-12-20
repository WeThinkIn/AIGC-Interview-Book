# 1373. 二叉搜索子树的最大键值和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-bst-in-binary-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求二叉树所有严格二叉搜索子树中最大的节点值总和，允许选空树。

## 后序汇总搜索子树的上下界和键值和

后序计算每棵子树的最小值、最大值与总和。若左侧最大值小于根且右侧最小值大于根就合并，否则用必定越界的状态标记非法。

## 为什么成立

左右子树内部已通过检验时，只需用两个极值判断跨根的所有大小关系。非法标记无法在祖先处通过检验，因而每次参与最值比较的子树均合法。

## Python 3 实现

```python
class Solution:
    def maxSumBST(self, root):
        inf = float("inf")
        states = {None: (inf, -inf, 0)}
        todo = [(root, False)]
        ans = 0
        while todo:
            node, done = todo.pop()
            if not done:
                todo.append((node, True))
                if node.right:
                    todo.append((node.right, False))
                if node.left:
                    todo.append((node.left, False))
                continue
            a, b, s = states.pop(node.left) if node.left else states[None]
            c, d, t = states.pop(node.right) if node.right else states[None]
            x = node.val
            if b < x < c:
                total = x + s + t
                ans = max(ans, total)
                states[node] = (min(a, x), max(d, x), total)
            else:
                states[node] = (-inf, inf, 0)
        return ans
```

时间为 O(n) 期望，辅助空间为 O(h)，h 为树高。

## 边界与验证

答案从零开始以覆盖全负树。相等键不满足严格顺序。子树状态合并后及时释放。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
