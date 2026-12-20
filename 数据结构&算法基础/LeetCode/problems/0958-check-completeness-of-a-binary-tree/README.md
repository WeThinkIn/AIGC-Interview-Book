# 958. 二叉树的完全性检验

[力扣中国站原题](https://leetcode.cn/problems/check-completeness-of-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断二叉树是否除最后一层之外全部填满，且最后一层靠左连续排列。

## 层序遍历检查空位之后是否还有节点

层序队列同时保留空孩子。第一次遇见空位后设置标记，再遇到非空节点就返回假。

## 为什么成立

按从上到下、从左到右排列所有位置时，完全二叉树的有效节点必须恰好占据一个连续前缀，该条件也足以保证完全性。

## Python 3 实现

```python
class Solution:
    def isCompleteTree(self, root):
        q = [root]
        gap = False
        for node in q:
            if node is None:
                gap = True
            else:
                if gap:
                    return False
                q.append(node.left)
                q.append(node.right)
        return True
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

只有右孩子的节点会先出现空左孩子再出现非空右孩子，因此可直接识别。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
