# 2038. 如果相邻两个颜色均相同则删除当前颜色

[力扣中国站原题](https://leetcode.cn/problems/remove-colored-pieces-if-both-neighbors-are-the-same-color/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

双方轮流删除被同色邻居夹住的己方字符，无法操作时输，判断先手是否获胜。

## 按同色连续三元组比较双方可操作次数

扫描所有长度为三的相邻窗口。三个 A 给先手增加一次机会，三个 B 给后手增加一次机会，比较净差是否为正。

## 为什么成立

长度 L 的同色段可操作 max(0,L−2) 次，正好等于其中连续同色三元组的数量。操作只能缩短段的内部，不能消除整段或改变对手的可操作数，因此比较两边总次数即可。

## Python 3 实现

```python
class Solution:
    def winnerOfGame(self, colors):
        adv = 0
        for i in range(2, len(colors)):
            if colors[i] == colors[i - 1] == colors[i - 2]:
                adv += 1 if colors[i] == "A" else -1
        return adv > 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先手先消耗自己的机会，机会相同会先无路可走。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 字符串 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
