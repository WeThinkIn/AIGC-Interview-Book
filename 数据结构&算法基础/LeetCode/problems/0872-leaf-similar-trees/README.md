# 872. 叶子相似的树

[力扣中国站原题](https://leetcode.cn/problems/leaf-similar-trees/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断两棵树从左到右的叶子值序列是否完全相同。

## 用两个生成器同步遍历叶子

给两棵树都使用显式栈，先压右孩子再压左孩子，只在遇到叶子时产生一个值。逐对比较，无需预先保存完整序列。

## 为什么成立

每个左子树的叶子都先于右子树的叶子产生，两边的迭代顺序与给定叶序一致。所有对应值都相同且同时结束就满足要求。

## Python 3 实现

```python
from itertools import zip_longest


class Solution:
    def leafSimilar(self, root1, root2):
        def leaves(root):
            stack = [root]
            while stack:
                p = stack.pop()
                if not p.left and not p.right:
                    yield p.val
                else:
                    if p.right:
                        stack.append(p.right)
                    if p.left:
                        stack.append(p.left)

        return all(x == y for x, y in zip_longest(leaves(root1), leaves(root2)))
```

时间为 O(m+n)，辅助空间为 O(h₁+h₂)，分别为两棵树的高度。

## 边界与验证

序列长度不同也应判否，使用补空值的配对迭代来识别多余元素。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
