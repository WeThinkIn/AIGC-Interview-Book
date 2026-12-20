# 672. 灯泡开关 Ⅱ

[力扣中国站原题](https://leetcode.cn/problems/bulb-switcher-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/bulb-switcher-ii/submissions/764152322/)已核对 80/80 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 95.56%。 [查看同语言对比](../../官方判题.md)

四种开关恰按给定次数，求灯泡可能出现的不同状态数。

## 把操作归约成三个独立的按键奇偶量

按两次同一按钮会抵消，全部翻转等于奇数位和偶数位各翻一次。至少三盏灯时，前三盏就能区分三个独立翻转量，按一、二、至少三次分别可得到四、七、八种结果。

## 为什么成立

前三位上四个按钮的掩码为 111、010、101、100。按两次给出零与六种不同的两两异或，按三次覆盖全部八种。再多一次可对已完整的状态集合统一异或任一按钮。截断到两位时一次只有三种，两次即可覆盖四种；一位时一次就能覆盖两种。

## Python 3 实现

```python
class Solution:
    def flipLights(self, n, presses):
        if presses == 0:
            return 1
        if n == 1:
            return 2
        if n == 2:
            return 3 if presses == 1 else 4
        return 4 if presses == 1 else 7 if presses == 2 else 8
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

零次只有初始状态。按键次数恰好为给定值，不能直接统计至多按若干次的并集。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 深度优先搜索 · 广度优先搜索 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
