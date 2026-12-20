# 971. 翻转二叉树以匹配先序遍历

[力扣中国站原题](https://leetcode.cn/problems/flip-binary-tree-to-match-preorder-traversal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

用尽量少的左右子树交换，让二叉树的前序遍历等于给定序列。

## 根据下一个前序值判定必要翻转

按目标序列检查当前根。有两个孩子且下一个目标不是左孩子时，记录一次翻转，改为先访问右孩子。

## 为什么成立

节点值互异，下一项唯一决定必须先访问哪棵子树。只有左右都存在且必须先访问右子树时才需要翻转，所以所有记录的翻转都是必要的。

## Python 3 实现

```python
class Solution:
    def flipMatchVoyage(self, root, voyage):
        stack = [root]
        ans = []
        i = 0
        while stack:
            p = stack.pop()
            if p.val != voyage[i]:
                return [-1]
            i += 1
            if p.left and p.right and p.left.val != voyage[i]:
                ans.append(p.val)
                stack.append(p.left)
                stack.append(p.right)
            else:
                if p.right:
                    stack.append(p.right)
                if p.left:
                    stack.append(p.left)
        return ans
```

时间为 O(n)，辅助空间为 O(h)，不含输出。

## 边界与验证

只有一个孩子时交换不改变前序，不应计入。任何已访问节点与预期不符都意味着无解。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
