# 1302. 层数最深叶子节点的和

[力扣中国站原题](https://leetcode.cn/problems/deepest-leaves-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

把二叉树中深度最大的所有叶子值相加。

## 逐层替换并只对末层求和

当前列表存放深度相同的节点。先找下一层，若下一层为空，再对当前层求和。

## 为什么成立

逐层展开不会跳过任何节点。最后一个非空层不可能含有带孩子的节点，且所有更浅的叶子均被排除。

## Python 3 实现

```python
class Solution:
    def deepestLeavesSum(self, root):
        layer = [root] if root else []
        while layer:
            children = [c for v in layer for c in (v.left, v.right) if c]
            if not children:
                return sum(v.val for v in layer)
            layer = children
        return 0
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

只有根时，第一层也就是最深层。左右子树的深度可以不同。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
