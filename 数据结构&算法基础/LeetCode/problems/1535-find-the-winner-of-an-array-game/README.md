# 1535. 找出数组游戏的赢家

[力扣中国站原题](https://leetcode.cn/problems/find-the-winner-of-an-array-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每轮比较队首两个数字，较大者留在队首，较小者移到队尾，求先连续胜出 k 次的数字。

## 扫描未挑战元素并维护擂主的连胜次数

只需让当前擂主与后续未登场的元素依次比较。遇到更大的值就换擂主，并把这一场计为新擂主第一胜。

## 为什么成立

在所有原始元素都完成首次比较前，失败者都排在尚未登场的元素后面。若一轮扫描还未分胜负，当前擂主就是全局最大值，以后不会被替换。

## Python 3 实现

```python
class Solution:
    def getWinner(self, arr, k):
        champ = arr[0]
        wins = 0
        for i in range(1, len(arr)):
            if arr[i] > champ:
                champ = arr[i]
                wins = 0
            wins += 1
            if wins >= k:
                return champ
        return champ
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

k 很大也只需扫描一次。第一次挑战就换擂主时不能把刚赢的这一场漏掉。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
