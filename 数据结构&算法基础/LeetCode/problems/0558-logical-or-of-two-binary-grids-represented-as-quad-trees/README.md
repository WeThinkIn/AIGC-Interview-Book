# 558. 四叉树交集

[力扣中国站原题](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/submissions/764161496/)已核对 61/61 个用例。运行时间 64 ms，击败 **55.36%**，内存 19.5 MB，击败 91.07%。 [查看同语言对比](../../官方判题.md)

对两棵四叉树表示的二值矩阵按位取逻辑或，返回压缩后的四叉树。

## 按逻辑或短路，并归并同值叶节点

有一侧是全一叶节点，整块结果就为一。遇到全零区域可直接沿用另一侧。其余情况分别合并四个象限，最后尝试压缩四个叶节点。

## 为什么成立

两棵树每次递归都对应矩阵中的同一块。叶节点直接使用逻辑或的恒等式，内部节点分区独立求值后合并，逐格结果保持一致。

## Python 3 实现

```python
class Solution:
    def intersect(self, quadTree1, quadTree2):
        def merge(a, b):
            if a.isLeaf:
                return a if a.val else b
            if b.isLeaf:
                return b if b.val else a
            tl = merge(a.topLeft, b.topLeft)
            tr = merge(a.topRight, b.topRight)
            bl = merge(a.bottomLeft, b.bottomLeft)
            br = merge(a.bottomRight, b.bottomRight)
            if (
                tl.isLeaf
                and tr.isLeaf
                and bl.isLeaf
                and br.isLeaf
                and tl.val == tr.val == bl.val == br.val
            ):
                return tl
            return Node(False, False, tl, tr, bl, br)

        return merge(quadTree1, quadTree2)
```

时间为 O(k)，k 为比较的节点对数，辅助空间为 O(h) 递归栈。

## 对照实现 · 命中叶子即复用子树，合并同值象限

直接递归调用求交接口。遇到常量区域时用按位或的恒等式提前结束，两个内部区域则逐象限处理并检查是否可压缩。

真与任意区域做或得到真，假与任意区域做或得到原区域。四个子区域相同且都是叶子时返回其中一个叶子即可表示整个区域。

时间为 O(v)，v 为实际处理的节点对数，辅助空间为 O(h)，h 为递归深度，不计输出。输入子树可能与输出共享，调用者后续若要独立修改，应另行复制节点。

```python
class Solution:
    def intersect(self, quadTree1, quadTree2):
        a, b = quadTree1, quadTree2
        if a.isLeaf:
            return a if a.val else b
        if b.isLeaf:
            return b if b.val else a
        merge = self.intersect
        tl = merge(a.topLeft, b.topLeft)
        tr = merge(a.topRight, b.topRight)
        bl = merge(a.bottomLeft, b.bottomLeft)
        br = merge(a.bottomRight, b.bottomRight)
        if (
            tl.isLeaf
            and tr.isLeaf
            and bl.isLeaf
            and br.isLeaf
            and tl.val == tr.val == bl.val == br.val
        ):
            return tl
        return Node(True, False, tl, tr, bl, br)
```

## 边界与验证

题名中有“交集”，实际要求是逻辑或。返回值会共享未修改的输入子树，后续若需要独立修改应先复制。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
