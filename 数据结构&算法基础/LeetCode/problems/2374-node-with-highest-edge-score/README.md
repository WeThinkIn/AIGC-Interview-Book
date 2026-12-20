# 2374. 边积分最高的节点

[力扣中国站原题](https://leetcode.cn/problems/node-with-highest-edge-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每个节点的边积分等于所有指向它的起点编号之和，返回积分最大且编号最小的点。

## 按终点汇总所有入边的起点编号

遍历出边数组，将每个下标累加到对应终点。在积分数组中找最大值首次出现的位置。

## 为什么成立

每条边只为其终点贡献一次起点编号，累加结束后正好得到全部节点的边积分。数组的首次匹配位置自然处理同分时的编号优先级。

## Python 3 实现

```python
class Solution:
    def edgeScore(self, edges):
        scores = [0] * len(edges)
        for i, v in enumerate(edges):
            scores[v] += i
        return scores.index(max(scores))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

没有入边的节点得零分。起点零也有出边，但贡献值为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
