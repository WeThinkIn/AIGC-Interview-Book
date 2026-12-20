# 508. 出现次数最多的子树元素和

[力扣中国站原题](https://leetcode.cn/problems/most-frequent-subtree-sum/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/most-frequent-subtree-sum/submissions/764147475/)已核对 58/58 个用例。运行时间 5 ms，击败 **37.21%**，内存 21.9 MB，击败 5.32%。 [查看同语言对比](../../官方判题.md)

求所有子树和中出现最频繁的值。

## 后序合并子树和并计数

显式栈区分进入与退出节点。退出时取走两个孩子的子树和，加上当前值并更新频次表。

## 为什么成立

孩子的退出一定在父节点之前，且每棵非空子树只由它的根代表一次，汇总频次因此与实际出现次数相符。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        todo = [(root, False)]
        sums = {}
        freq = Counter()
        while todo:
            node, done = todo.pop()
            if done:
                s = node.val + sums.pop(node.left, 0) + sums.pop(node.right, 0)
                freq[s] += 1
                sums[node] = s
            else:
                todo.append((node, True))
                if node.right:
                    todo.append((node.right, False))
                if node.left:
                    todo.append((node.left, False))
        top = max(freq.values())
        return [s for s, k in freq.items() if k == top]
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 对照实现 · 逆序汇总子树并集中计数

先把孩子追加到列表尾部，保证父节点在孩子之前。再反向处理，保存每个节点的子树和，统一统计频次。

逆序遍历时两个孩子的和均已确定。左右子树不相交，连同当前值相加就得到整棵子树的和。每个节点恰好贡献一次。

时间为 O(n) 期望，辅助空间为 O(n)。空孩子贡献零，但空树本身不写入频次表。相同子树和可能来自不同结构。

```python
from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        totals = {None: 0}
        sums = []
        for node in reversed(order):
            value = node.val + totals[node.left] + totals[node.right]
            totals[node] = value
            sums.append(value)
        counts = Counter(sums)
        best = max(counts.values())
        return [v for v, f in counts.items() if f == best]
```

## 边界与验证

空孩子贡献零，但它不算一棵需要计数的子树。显式栈也适用于退化的长链。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 哈希表 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
