# 951. 翻转等价二叉树

[力扣中国站原题](https://leetcode.cn/problems/flip-equivalent-binary-trees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断两棵二叉树能否通过任意交换某些节点的左右子树变为相同的树。

## 由唯一节点值确定是否交换左右孩子

依次取出待匹配的节点对。根值相同后，根据左孩子值是否相同，决定同侧比较还是交叉比较。

## 为什么成立

每棵树中节点值唯一，若左孩子值不同，左孩子只能与另一棵树的右孩子匹配。每一步都检查两对子树，全部匹配就能构造出对应的翻转。

## Python 3 实现

```python
class Solution:
    def flipEquiv(self, root1, root2):
        stack = [(root1, root2)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            if not a or not b or a.val != b.val:
                return False
            left_a = a.left.val if a.left else None
            left_b = b.left.val if b.left else None
            if left_a == left_b:
                stack.append((a.left, b.left))
                stack.append((a.right, b.right))
            else:
                stack.append((a.left, b.right))
                stack.append((a.right, b.left))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

空指针用 None 表示以区别值为零的节点。允许重复值时不能只用孩子根值选择方向。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
