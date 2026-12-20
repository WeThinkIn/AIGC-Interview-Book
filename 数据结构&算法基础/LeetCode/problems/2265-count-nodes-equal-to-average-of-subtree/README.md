# 2265. 统计值等于子树平均值的节点数

[力扣中国站原题](https://leetcode.cn/problems/count-nodes-equal-to-average-of-subtree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

统计有多少节点的值恰好等于以自己为根的整棵子树平均值向下取整的结果。

## 迭代后序遍历汇总子树大小与总和

显式栈先访问左右子树，再回到父节点。结果栈保存已经完成的子树总和和节点数，把左右两项与当前节点合并后进行整除比较。

## 为什么成立

左右子树与根节点构成互不相交的完整子树。后序访问保证左右统计量在合并前已知，因此每个节点都用到了自己完整子树的数据。

## Python 3 实现

```python
class Solution:
    def averageOfSubtree(self, root):
        stack = [(root, False)]
        results = []
        ans = 0
        while stack:
            node, visited = stack.pop()
            if not node:
                results.append((0, 0))
            elif visited:
                b, y = results.pop()
                a, x = results.pop()
                total = a + b + node.val
                size = x + y + 1
                ans += total // size == node.val
                results.append((total, size))
            else:
                stack.append((node, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
        return ans
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

空孩子贡献零个节点，叶子总能满足条件。显式栈可以处理接近递归深度上限的单链树。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
