# LCR 143. 子结构判断

[力扣中国站原题](https://leetcode.cn/problems/shu-de-zi-jie-gou-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断一棵非空二叉树是否能在另一棵树的某个节点开始，按指定方向匹配全部节点和数值。

## 枚举匹配起点，只沿目标树存在的分支检查

遍历主树，找到根值相同的候选节点后，用另一个栈同步检查两棵子树。只为目标树实际存在的左右孩子添加待匹配任务。

## 为什么成立

目标树的每个非空节点要求主树在相同相对路径上有一个等值节点。同步检查覆盖所有这些要求，主树多出的其他分支不会影响条件。

## Python 3 实现

```python
class Solution:
    def isSubStructure(self, A, B):
        if not A or not B:
            return False
        todo = [A]
        while todo:
            root = todo.pop()
            if root.val == B.val:
                pairs = [(root, B)]
                while pairs:
                    x, y = pairs.pop()
                    if x is None or x.val != y.val:
                        break
                    if y.left:
                        pairs.append((x.left, y.left))
                    if y.right:
                        pairs.append((x.right, y.right))
                else:
                    return True
            if root.left:
                todo.append(root.left)
            if root.right:
                todo.append(root.right)
        return False
```

时间为 最坏 O(nm)，辅助空间为 O(h₁+h₂)。

## 边界与验证

目标树本身为空时返回假。匹配过程中目标的某个子节点为空则表示该方向没有额外要求。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
