# 501. 二叉搜索树中的众数

[力扣中国站原题](https://leetcode.cn/problems/find-mode-in-binary-search-tree/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/find-mode-in-binary-search-tree/submissions/764147391/)已核对 25/25 个用例。运行时间 2 ms，击败 **76.56%**，内存 21.7 MB，击败 72.44%。 [查看同语言对比](../../官方判题.md)

找出含重复键的二叉搜索树中所有出现次数最多的值。

## 两遍 Morris 中序扫描

以中序前驱的空右指针作为回到当前节点的临时路径，第二次遇见时恢复。第一遍统计最长同值段，第二遍只输出达到最大长度的段。

## 为什么成立

中序序列非递减，同值一定相邻。每次临时连接都恰好建立和移除一次，两次完整扫描后的树与原树一致。

## Python 3 实现

```python
class Solution:
    def findMode(self, root):
        def values():
            p = root
            while p:
                if p.left:
                    before = p.left
                    while before.right and before.right is not p:
                        before = before.right
                    if not before.right:
                        before.right = p
                        p = p.left
                        continue
                    before.right = None
                yield p.val
                p = p.right

        def counts():
            last, length = None, 0
            for value in values():
                if length and value != last:
                    yield last, length
                    length = 0
                last, length = value, length + 1
            if length:
                yield last, length

        best = max((n for _, n in counts()), default=0)
        return [v for v, n in counts() if n == best]
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 对照实现 · 一次中序遍历维护连续段众数

借助显式栈按非降序读出节点。连续计数超过历史最大值时清空旧候选，恰好相等时追加。

相同键在中序序列中必定相邻。每一段只在计数首次达到当前峰值时追加一次。若后续超过峰值，旧值便不再是众数，可以整体替换。

时间为 O(n)，辅助空间为 O(h + n)，h 为树高，临时候选最多 n 个。若所有键互异，每个键都要输出。中途可能出现很多并列候选，即使最终只剩一个众数也需计算这部分内存。

```python
class Solution:
    def findMode(self, root):
        stack, result = [], []
        last = None
        longest = repeat = 0
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            x = root.val
            repeat = repeat + 1 if x == last else 1
            last = x
            if repeat > longest:
                result = [x]
                longest = repeat
            elif repeat == longest:
                result.append(x)
            root = root.right
        return result
```

## 边界与验证

第一遍只保存最大次数，可以避免为后来会被淘汰的众数提前分配数组。遍历中途不能退出。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
