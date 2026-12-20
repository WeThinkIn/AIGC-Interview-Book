# 2571. 将整数减少到零需要的最少操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-reduce-an-integer-to-0/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每步可以加或减一个二的幂，求把正整数变为零的最少步数。

## 将连续低位的一进位合并

找最低置位。如果相邻高位也是一，就加上最低位权触发进位。否则直接减去最低位权。

## 为什么成立

最短的带符号二进制表示无需同位重复，因为相反项可抵消，同号项可合并。若相邻两位非零，异号时可合成一项，同号时能用反向低位和更高一位替代，不增加项数。因而存在没有相邻非零位的最优表示，低两位就唯一决定本次加减。

## Python 3 实现

```python
class Solution:
    def minOperations(self, n):
        ans = 0
        while n:
            low = n & -n
            n = n + low if n & (low << 1) else n - low
            ans += 1
        return ans
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

低位为一串连续的一时一次进位可同时消去多位。单个二的幂只需一步。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 位运算 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
