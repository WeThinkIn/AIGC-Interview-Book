# LCR 187. 破冰游戏

[力扣中国站原题](https://leetcode.cn/problems/yuan-quan-zhong-zui-hou-sheng-xia-de-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

成员围成一圈从零号开始计数，每轮移除第 target 位，求最后留下的原始编号。

## 从只剩一人开始逆推幸存者编号

移除一人后，把下一位重新编号为零。已知少一人时的幸存下标，将它加上计数步长并对当前人数取模，即可换回移除之前的下标。

## 为什么成立

一人时幸存编号为零。由 size−1 人推广到 size 人时，新的零号对应旧序列中 target 对 size 取模的位置，后续编号只需同样平移。

## Python 3 实现

```python
class Solution:
    def iceBreakingGame(self, num, target):
        winner = 0
        for size in range(2, num + 1):
            winner = (winner + target) % size
        return winner
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

编号从零开始，出局位置是 target−1，下一轮从 target 对应的位置重新计数。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
