# 3222. 求出硬币游戏的赢家

[力扣中国站原题](https://leetcode.cn/problems/find-the-winning-player-in-coin-game/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3201-3300.md)

两人轮流拿走面值总和恰好为 115 的硬币，硬币面值为 75 和 10，无法继续者输。

## 算出唯一合法取法的可执行次数

每次必须取一枚 75 和四枚 10，总共能执行的次数等于两种资源所能支撑轮数的较小者。

## 为什么成立

只用面值十无法得到一百一十五，两枚七十五又已经超额。唯一选择使整个对局长度固定，奇数次时先手完成最后一步。

## Python 3 实现

```python
class Solution:
    def winningPlayer(self, x, y):
        return "Alice" if min(x, y // 4) % 2 else "Bob"
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

若开始就不足四枚面值十的硬币，先手直接失败，零次应归入偶数情况。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 博弈 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
