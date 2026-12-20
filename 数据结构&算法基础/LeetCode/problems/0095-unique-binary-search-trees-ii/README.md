# 95. 不同的二叉搜索树 II

[力扣中国站原题](https://leetcode.cn/problems/unique-binary-search-trees-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/unique-binary-search-trees-ii/submissions/764036230/)已核对 8/8 个用例。运行时间 3 ms，击败 **81.80%**，内存 20.6 MB，击败 6.26%。 [查看同语言对比](../../官方判题.md)

列出用 1 到 n 各一次构成的所有不同二叉搜索树。

## 共享不可变树形，再创建独立节点

先按节点总数缓存所有树形。选择左子树大小后，右子树大小也随之确定。组合两边树形，最后按中序范围为每棵树分配新的节点和值。

## 为什么成立

根节点左边有 k 个节点时，根值必然是当前范围中第 k+1 小的值。每棵树都有唯一的左右规模和子树形状，枚举不会重复或遗漏。Cₙ 为第 n 个卡特兰数。

## Python 3 实现

```python
from functools import cache


class Solution:
    def generateTrees(self, n: int):
        @cache
        def shapes(size):
            if size == 0:
                return (None,)
            found = []
            for left in range(size):
                for a in shapes(left):
                    for b in shapes(size - 1 - left):
                        found.append((left, a, b))
            return tuple(found)

        def create(shape, start):
            if shape is None:
                return None
            count, a, b = shape
            value = start + count
            return TreeNode(value, create(a, start), create(b, value + 1))

        return [create(shape, 1) for shape in shapes(n)]
```

时间为 O(n·Cₙ)，辅助空间为 O(Cₙ + n)，不含输出。

## 边界与验证

空子树对应一种可组合的选择。若直接复用带值的可变节点，多棵输出树可能共享子树，修改一棵会影响其他树。

本地通过 2 组公开输入和 8 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
