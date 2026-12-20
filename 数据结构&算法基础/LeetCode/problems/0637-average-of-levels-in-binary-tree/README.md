# 637. 二叉树的层平均值

[力扣中国站原题](https://leetcode.cn/problems/average-of-levels-in-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/average-of-levels-in-binary-tree/submissions/764150395/)已核对 66/66 个用例。运行时间 1 ms，击败 **57.65%**，内存 20.7 MB，击败 69.85%。 [查看同语言对比](../../官方判题.md)

返回二叉树从根向下每一层的节点平均值。

## 逐层累加后统一除以节点数

遍历当前列表时累计总和并收集所有非空孩子，一层结束后才做除法。

## 为什么成立

根层只有根，下一层每个节点都只对应一个父节点，因此收集的孩子恰好构成下一层，节点值也只在所属层参与一次计算。

## Python 3 实现

```python
class Solution:
    def averageOfLevels(self, root):
        level = [root]
        ans = []
        while level:
            following = []
            total = 0
            for p in level:
                total += p.val
                if p.left:
                    following.append(p.left)
                if p.right:
                    following.append(p.right)
            ans.append(total / len(level))
            level = following
        return ans
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

总和先用整数累加，最后转成浮点平均值，负数和大整数都无需特殊处理。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
