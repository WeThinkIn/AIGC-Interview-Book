# 464. 我能赢吗

中等 · 算法 · [原题](https://leetcode.cn/problems/can-i-win/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../463/README.md) · [下一题](../465/README.md)

双方轮流从一到 n 中选尚未使用的数字，累加值先达到目标者胜，判断先手能否必胜。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/can-i-win/submissions/764050918/) | 58/58 | 2571 ms | 29.53% | 252.2 MB | 10.67% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/can-i-win/submissions/764147172/) | 58/58 | 898 ms | 99.64% | 24.3 MB | 99.64% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用已选数字集合记忆博弈结果

用位掩码表示已使用的数字。从当前局面枚举可选数字，若能立刻达标或使对方进入必败局面，就记为必胜。

### 为什么成立

已选集合决定当前总和及剩余可选数字，选择顺序无需记录。每步都扩大集合，沿状态递归到终局后，必胜与必败由所有后继的结果唯一确定。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(2ⁿ)`。

### 边界条件

全体数字之和不足目标时，没有一方可以获胜，需提前返回假。

### Python 3 · 基础解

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

## 用剩余数字的位掩码直接索引一字节胜负表

将尚未选择的数字编码成位集合，直接以掩码寻址。零表示未求解，一和二表示当前行动方必胜或必败。通过最高有效位找到最大候选，只遍历仍可用的数字。

已用数的和由剩余集合唯一决定，目标差无需重复作为缓存键。若可直接达标或能给对手留下必败局，当前局面必胜，所有选择均不可行才是必败。

时间为 O(n·2ⁿ)，辅助空间为 O(2ⁿ)，每个状态占一个字节，另有 O(n) 栈。总和恰等于目标时必须取完，按 n 的奇偶判定。目标为 n+1 时对方总能取到足够大的另一数。题目 n≤20，最大全表只有 1 MiB。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

剩余目标由已选数字集合唯一确定，只需用位掩码缓存胜负。优先试大数，直接达标或能把对手送入必败状态都算取胜。先排除总和不足，所有数恰好用完时直接看奇偶。时间上界 O(m·2^m)，空间 O(2^m)。

### C++

```cpp
class Solution {
public:
    bool canIWin(int maxChoosableInteger, int desiredTotal) {
        int m = maxChoosableInteger, s = m * (m + 1) / 2;
        if (desiredTotal <= m) return true;
        if (s <= desiredTotal) return s == desiredTotal && m % 2 == 1;
        vector<signed char> memo(1 << m);
        auto win = [&](auto&& self, int mask, int left) -> bool {
            if (memo[mask]) return memo[mask] > 0;
            for (int x = m; x > 0; x--) {
                int bit = 1 << (x - 1);
                if (mask & bit) continue;
                if (x >= left || !self(self, mask | bit, left - x)) {
                    memo[mask] = 1;
                    return true;
                }
            }
            memo[mask] = -1;
            return false;
        };
        return win(win, 0, desiredTotal);
    }
};
```

### Java

```java
class Solution {
    private boolean win(int mask, int left, int m, byte[] memo) {
        if (memo[mask] != 0) return memo[mask] > 0;
        for (int x = m; x > 0; x--) {
            int bit = 1 << (x - 1);
            if ((mask & bit) != 0) continue;
            if (x >= left || !win(mask | bit, left - x, m, memo)) {
                memo[mask] = 1;
                return true;
            }
        }
        memo[mask] = -1;
        return false;
    }
    public boolean canIWin(int maxChoosableInteger, int desiredTotal) {
        int m = maxChoosableInteger, s = m * (m + 1) / 2;
        if (desiredTotal <= m) return true;
        if (s <= desiredTotal) return s == desiredTotal && m % 2 == 1;
        return win(0, desiredTotal, m, new byte[1 << m]);
    }
}
```

## 本地复核

基础解 通过 3 + 65 组、对照解 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
