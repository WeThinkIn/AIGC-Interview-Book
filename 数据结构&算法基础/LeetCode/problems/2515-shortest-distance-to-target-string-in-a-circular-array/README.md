# 2515. 到目标字符串的最短距离

[力扣中国站原题](https://leetcode.cn/problems/shortest-distance-to-target-string-in-a-circular-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在环形单词数组里每步可往任一方向移动一格，求从指定起点到目标单词的最短距离。

## 对每个目标位置比较环上两种方向

遍历所有等于目标的下标，计算与起点的绝对距离以及总长减去该距离，保留较小值并更新全局答案。

## 为什么成立

环上两点之间只有两条不重复节点的路径，长度之和正好是环长。任一来回绕行都不能缩短距离，故只需比较这两个方向。

## Python 3 实现

```python
class Solution:
    def closestTarget(self, words, target, startIndex):
        n = len(words)
        best = n
        for i, w in enumerate(words):
            if w == target:
                d = abs(i - startIndex)
                best = min(best, d, n - d)
        return best if best < n else -1
```

时间为 O(nL)，L 为最大单词长度，辅助空间为 O(1)。

## 边界与验证

起点就是目标时返回零。若没有匹配的单词，返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
