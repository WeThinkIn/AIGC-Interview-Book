# 107. 二叉树的层序遍历 II

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-level-order-traversal-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-level-order-traversal-ii/submissions/764036650/)已核对 34/34 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 48.38%。 [查看同语言对比](../../官方判题.md)

自底向上返回二叉树各层，同一层从左到右。

## 层序遍历后翻转层次

按自然层序写入各行，最后一次性翻转外层列表。

## 为什么成立

父节点按从左到右展开，先左后右加入孩子就能保持行内顺序。翻转外层只改变层与层的位置。

## Python 3 实现

```python
class Solution:
    def levelOrderBottom(self, root):
        if not root:
            return []
        ans, layer = [], [root]
        while layer:
            ans.append([p.val for p in layer])
            layer = [q for p in layer for q in (p.left, p.right) if q]
        ans.reverse()
        return ans
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

空树返回空列表。每次往列表开头插入一行会增加移动开销。

本地通过 3 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
