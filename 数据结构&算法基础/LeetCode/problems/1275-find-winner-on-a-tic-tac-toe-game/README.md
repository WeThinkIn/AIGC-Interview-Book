# 1275. 找出井字棋的获胜者

[力扣中国站原题](https://leetcode.cn/problems/find-winner-on-a-tic-tac-toe-game/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

根据井字棋的合法落子顺序，返回赢家或判断棋局为平局、尚未结束。

## 累加每条可能获胜直线的符号和

分别维护三行、三列和两条对角线的得分。先手记正一，后手记负一，每次只更新经过当前格子的直线。

## 为什么成立

每条线恰有三个位置，得分绝对值达到三等价于这三个位置全被同一方占据。最后落下的一子一定在新完成的线上。

## Python 3 实现

```python
class Solution:
    def tictactoe(self, moves):
        counts = [0] * 8
        for i, (x, y) in enumerate(moves):
            value = 1 if i % 2 == 0 else -1
            lines = [x, 3 + y]
            if x == y:
                lines.append(6)
            if x + y == 2:
                lines.append(7)
            for p in lines:
                counts[p] += value
                if abs(counts[p]) == 3:
                    return "A" if value == 1 else "B"
        return "Draw" if len(moves) == 9 else "Pending"
```

时间为 固定棋盘 O(1)，辅助空间为 O(1)。

## 边界与验证

中心同时影响两条对角线。无人获胜且盘满才是平局。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
