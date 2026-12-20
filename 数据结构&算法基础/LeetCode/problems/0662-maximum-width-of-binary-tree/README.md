# 662. 二叉树最大宽度

[力扣中国站原题](https://leetcode.cn/problems/maximum-width-of-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-width-of-binary-tree/submissions/764151790/)已核对 117/117 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.1 MB，击败 22.57%。 [查看同语言对比](../../官方判题.md)

在两端非空节点之间也计入空位，求二叉树最大层宽。

## 对每层的完全二叉树编号做平移

给左右孩子分配两倍下标和两倍下标加一。生成子层之前先减去当前层第一个节点的编号。

## 为什么成立

按完全二叉树的位置编号会保留中间空位，故最右编号减最左编号再加一就是宽度。统一平移只会令孩子编号整体平移相同的量，不影响任何差值。

## Python 3 实现

```python
class Solution:
    def widthOfBinaryTree(self, root):
        level = [(root, 0)]
        best = 1
        while level:
            offset = level[0][1]
            best = max(best, level[-1][1] - offset + 1)
            nxt = []
            for p, i in level:
                j = (i - offset) * 2
                if p.left:
                    nxt.append((p.left, j))
                if p.right:
                    nxt.append((p.right, j + 1))
            level = nxt
        return best
```

时间为 O(n)，辅助空间为 O(w)，w 为同层最多实际节点数。

## 边界与验证

只存实际存在的节点。每层归零能避免单边深树产生位数很大的编号。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
