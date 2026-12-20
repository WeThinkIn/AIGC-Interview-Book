# 2471. 逐层排序二叉树所需的最少操作数目

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-sort-a-binary-tree-by-level/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每次只能交换二叉树同一层的两个节点值，求让每一层都严格递增所需的最少交换次数。

## 将每层的排序置换拆成若干环

按层遍历，对本层下标按节点值排序，得到排序位置到原位置的置换。把每个位置上的错位下标依次换回自己的位置，统计交换次数。

## 为什么成立

所有值互异使目标排列唯一。长度为 t 的置换环至少需要 t−1 次交换才能变成 t 个单独位置，每次把一个下标送回原位即可达到下界。层间无法交换，因此各层最优次数直接相加。

## Python 3 实现

```python
class Solution:
    def minimumOperations(self, root):
        level = [root]
        total = 0
        while level:
            order = sorted(range(len(level)), key=lambda i: level[i].val)
            for i in range(len(order)):
                while order[i] != i:
                    j = order[i]
                    order[i], order[j] = order[j], order[i]
                    total += 1
            level = [v for node in level for v in (node.left, node.right) if v]
        return total
```

时间为 O(n log n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

空孩子不占该层位置。这里仅交换下标数组中的值，原树保持不变。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
