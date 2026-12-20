# 1022. 从根到叶的二进制数之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-root-to-leaf-binary-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每个节点为零或一，把每条根到叶的路径当作二进制数，求所有路径的数值之和。

## 将根路径的二进制值传给孩子

栈中保存节点和父路径的数值。访问时把父值左移一位并加上当前位，仅在叶子将路径值计入答案。

## 为什么成立

追加一个二进制位等价于此前数值乘二再加新位。每条完整路径都有唯一的叶子，遍历中恰好累加一次。

## Python 3 实现

```python
class Solution:
    def sumRootToLeaf(self, root):
        stack = [(root, 0)]
        total = 0
        while stack:
            node, x = stack.pop()
            x = (x << 1) | node.val
            if not node.left and not node.right:
                total += x
            if node.left:
                stack.append((node.left, x))
            if node.right:
                stack.append((node.right, x))
        return total
```

时间为 O(n)，按题目结果位宽计，辅助空间为 O(h)。

## 边界与验证

即使路径含前导零也能正确计算。只有一个孩子的节点仍是内部节点。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
