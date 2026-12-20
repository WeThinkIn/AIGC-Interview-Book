# 2236. 判断根结点是否等于子结点之和

[力扣中国站原题](https://leetcode.cn/problems/root-equals-sum-of-children/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

一棵树只有根与两个孩子，判断孩子的值相加是否等于根值。

## 比较根值与两个孩子的和

直接读取左、右孩子的值相加，并和根节点的值比较。

## 为什么成立

题目条件只涉及三个已给出的节点，等式成立与要求完全等价。

## Python 3 实现

```python
class Solution:
    def checkTree(self, root):
        return root.val == root.left.val + root.right.val
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

树固定含三个节点，不会遇到缺失孩子的情况，负数也可直接比较。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
