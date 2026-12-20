# 464. 我能赢吗

[力扣中国站原题](https://leetcode.cn/problems/can-i-win/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/can-i-win/submissions/764147172/)已核对 58/58 个用例。运行时间 898 ms，击败 **99.64%**，内存 24.3 MB，击败 99.64%。 [查看同语言对比](../../官方判题.md)

双方轮流从一到 n 中选尚未使用的数字，累加值先达到目标者胜，判断先手能否必胜。

## 用已选数字集合记忆博弈结果

用位掩码表示已使用的数字。从当前局面枚举可选数字，若能立刻达标或使对方进入必败局面，就记为必胜。

## 为什么成立

已选集合决定当前总和及剩余可选数字，选择顺序无需记录。每步都扩大集合，沿状态递归到终局后，必胜与必败由所有后继的结果唯一确定。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def canIWin(self, maxChoosableInteger, desiredTotal):
        n = maxChoosableInteger
        if desiredTotal <= n:
            return True
        if n * (n + 1) // 2 < desiredTotal:
            return False

        @lru_cache(None)
        def win(mask, rest):
            for v in range(n, 0, -1):
                bit = 1 << (v - 1)
                if mask & bit:
                    continue
                if v >= rest or not win(mask | bit, rest - v):
                    return True
            return False

        return win(0, desiredTotal)
```

时间为 O(n·2ⁿ)，辅助空间为 O(2ⁿ)。

## 对照实现 · 用剩余数字的位掩码直接索引一字节胜负表

将尚未选择的数字编码成位集合，直接以掩码寻址。零表示未求解，一和二表示当前行动方必胜或必败。通过最高有效位找到最大候选，只遍历仍可用的数字。

已用数的和由剩余集合唯一决定，目标差无需重复作为缓存键。若可直接达标或能给对手留下必败局，当前局面必胜，所有选择均不可行才是必败。

时间为 O(n·2ⁿ)，辅助空间为 O(2ⁿ)，每个状态占一个字节，另有 O(n) 栈。总和恰等于目标时必须取完，按 n 的奇偶判定。目标为 n+1 时对方总能取到足够大的另一数。题目 n≤20，最大全表只有 1 MiB。

```python
class Solution:
    def canIWin(self, maxChoosableInteger, desiredTotal):
        n = maxChoosableInteger
        if desiredTotal <= n:
            return True
        total = n * (n + 1) // 2
        if desiredTotal > total:
            return False
        if desiredTotal == total:
            return n % 2 == 1
        if desiredTotal == n + 1:
            return False
        memo = bytearray(1 << n)

        def win(remaining, need):
            saved = memo[remaining]
            if saved:
                return saved == 1
            if remaining.bit_length() >= need:
                memo[remaining] = 1
                return True
            choices = remaining
            while choices:
                value = choices.bit_length()
                bit = 1 << (value - 1)
                if not win(remaining ^ bit, need - value):
                    memo[remaining] = 1
                    return True
                choices ^= bit
            memo[remaining] = 2
            return False

        return win((1 << n) - 1, desiredTotal)
```

## 边界与验证

全体数字之和不足目标时，没有一方可以获胜，需提前返回假。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
