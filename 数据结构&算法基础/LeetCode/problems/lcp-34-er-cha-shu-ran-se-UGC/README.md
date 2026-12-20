# LCP 34. 二叉树染色

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-ran-se-UGC/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给二叉树部分节点染色，要求每个同色连通块不超过 k 个节点，求染色总价值最大值。

## 按经过子树根的连通块大小合并收益

树形动态规划中，下标零表示根未染色，正下标表示包含根的染色连通块大小。根不染色时两侧各取最大值，染色时枚举左右两侧接入的块大小。

## 为什么成立

只有经过当前根的块能继续向上合并，其他块已被隔开。合并后的连接大小为左右贡献加一，限制它不超过 k 就能维持全部连通块的合法性。

## Python 3 实现

```python
class Solution:
    def maxValue(self, root, k):
        stack = [(root, False)]
        done = []
        empty = [0] + [float("-inf")] * k
        while stack:
            node, seen = stack.pop()
            if not node:
                done.append(empty)
            elif seen:
                b = done.pop()
                a = done.pop()
                dp = [max(a) + max(b)] + [float("-inf")] * k
                for x in range(k):
                    if a[x] == float("-inf"):
                        continue
                    for y in range(k - x):
                        score = node.val + a[x] + b[y]
                        if score > dp[x + y + 1]:
                            dp[x + y + 1] = score
                done.append(dp)
            else:
                stack.extend(((node, True), (node.right, False), (node.left, False)))
        return max(done[0])
```

时间为 O(nk²)，辅助空间为 O(hk)，h 为树高。

## 边界与验证

空子树只允许状态零，其余状态用负无穷标记。使用显式栈避免长链递归过深。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
