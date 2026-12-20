# 2331. 计算布尔二叉树的值

[力扣中国站原题](https://leetcode.cn/problems/evaluate-boolean-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

二叉树叶节点是布尔值，内部节点表示逻辑或或逻辑与，求根表达式的结果。

## 按节点运算符递归求值并利用短路

叶节点直接返回布尔值。内部值为二时做逻辑或，其他内部节点做逻辑与。利用语言的短路规则，在左结果已决定答案时省去右子树。

## 为什么成立

叶节点返回的值与题目一致。若孩子能给出各自正确的布尔结果，父节点按运算符组合也正确。短路只跳过对最终结果没有影响的分支。

## Python 3 实现

```python
class Solution:
    def evaluateTree(self, root):
        def evaluate(node):
            if node.left is None:
                return bool(node.val)
            if node.val == 2:
                return evaluate(node.left) or evaluate(node.right)
            return evaluate(node.left) and evaluate(node.right)

        return evaluate(root)
```

时间为 最坏 O(n)，辅助空间为 O(h)。

## 边界与验证

真二叉树的内部节点都有两个孩子。值二和三表示运算符，不能直接将其视作布尔真。h 为树高。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
