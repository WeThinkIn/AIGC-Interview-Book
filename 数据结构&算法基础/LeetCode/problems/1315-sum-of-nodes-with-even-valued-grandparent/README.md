# 1315. 祖父节点值为偶数的节点和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-nodes-with-even-valued-grandparent/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

返回所有祖父值为偶数的节点之和。

## 从偶数祖父节点直接查看两层

遍历每个节点，若其值为偶数，则把它的每个孩子的左右孩子计入。

## 为什么成立

每个深度至少为二的节点恰有一个祖父，所以会且仅会在祖父为偶数时被加入一次。

## Python 3 实现

```python
class Solution:
    def sumEvenGrandparent(self, root):
        if not root:
            return 0
        stack = [root]
        ans = 0
        while stack:
            p = stack.pop()
            for c in (p.left, p.right):
                if c:
                    stack.append(c)
                    if p.val % 2 == 0:
                        if c.left:
                            ans += c.left.val
                        if c.right:
                            ans += c.right.val
        return ans
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

根和根的孩子没有祖父。当前节点的值本身并不决定它是否应该被加进答案。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
