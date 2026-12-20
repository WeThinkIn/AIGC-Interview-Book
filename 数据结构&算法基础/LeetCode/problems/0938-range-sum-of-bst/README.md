# 938. 二叉搜索树的范围和

[力扣中国站原题](https://leetcode.cn/problems/range-sum-of-bst/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计二叉搜索树中位于闭区间内的所有节点值之和。

## 利用二叉搜索树的有序性剪枝

显式栈遍历。只有当前值严格大于下界才考察左子树，严格小于上界才考察右子树。

## 为什么成立

左子树的每一个值都小于根，右子树都大于根。被剪去的子树不可能包含满足区间的节点。

## Python 3 实现

```python
class Solution:
    def rangeSumBST(self, root, low, high):
        stack = [root]
        answer = 0
        while stack:
            p = stack.pop()
            if low <= p.val <= high:
                answer += p.val
            if p.val > low and p.left:
                stack.append(p.left)
            if p.val < high and p.right:
                stack.append(p.right)
        return answer
```

时间为 O(h+k)，h 为树高，k 为命中节点数，辅助空间为 O(h)。

## 边界与验证

节点值互不相同，等于边界时可剪掉对应一侧。链状树使用显式栈避免深递归。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
