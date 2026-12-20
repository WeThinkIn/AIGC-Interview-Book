# 957. N 天后的牢房

[力扣中国站原题](https://leetcode.cn/problems/prison-cells-after-n-days/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

八间牢房按左右邻居是否一致同步更新，求 n 天后的各房间状态。

## 用重复状态跳过整段周期

将状态转为不可变元组并记录初次访问时剩余的天数。重复时根据两次剩余天数的差求周期，只模拟余下不足一个周期的天数。

## 为什么成立

下一状态完全由当前状态决定，因此同一状态再次出现后，之后的演化顺序必然重复。跳过完整周期不改变结果。

## Python 3 实现

```python
class Solution:
    def prisonAfterNDays(self, cells, n):
        state = tuple(cells)
        seen = {}
        while n:
            if state in seen:
                n %= seen[state] - n
                if not n:
                    break
            seen[state] = n
            state = (0,) + tuple(int(x == y) for x, y in zip(state, state[2:])) + (0,)
            n -= 1
        return list(state)
```

时间为 O(min(n,2⁸)·8)，辅助空间为 O(2⁸·8)。

## 边界与验证

每次更新都从旧状态同时读取。最外侧两间没有两个邻居，第一天起恒为零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
