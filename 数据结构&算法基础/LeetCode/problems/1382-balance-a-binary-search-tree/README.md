# 1382. 将二叉搜索树变平衡

[力扣中国站原题](https://leetcode.cn/problems/balance-a-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

将二叉搜索树调整为高度平衡的二叉搜索树，保留原来的全部键。

## 按中序收集原节点，再用中点重连

用迭代中序遍历按从小到大保存节点。用中间元素作根，递归把两边的半开区间分别连接为左右子树，直接复用原节点。

## 为什么成立

中序有序性保证每次选出的根都大于左侧且小于右侧。两边节点数相差至多一，递归按相同规则划分，所得子树高度至多相差一。

## Python 3 实现

```python
class Solution:
    def balanceBST(self, root):
        ordered = []
        stack = []
        node = root
        while stack or node:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            ordered.append(node)
            node = node.right

        def balance(l, r):
            if l >= r:
                return None
            mid = (l + r) // 2
            node = ordered[mid]
            node.left = balance(l, mid)
            node.right = balance(mid + 1, r)
            return node

        return balance(0, len(ordered))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

原树可能退化成长链，收集阶段使用显式栈。重建时即使一边为空也必须覆盖对应旧指针。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 树 · 深度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
