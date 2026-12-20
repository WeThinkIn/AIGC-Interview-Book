# 52. N 皇后 II

困难 · 算法 · [原题](https://leetcode.cn/problems/n-queens-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../51/README.md) · [下一题](../53/README.md)

只统计 n 皇后的有效摆法数量，无需输出棋盘。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/n-queens-ii/submissions/764034720/) | 9/9 | 1 ms | 97.19% | 19 MB | 89.02% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按第一行的镜像关系减少搜索

三个整数记录已经使用的列及下一行受威胁的两类斜线。首行只枚举左半部分，各分支解数乘二。奇数列时单独枚举首行中点。

### 为什么成立

沿棋盘竖直中线做镜像，会把首行靠左的方案一一对应到首行靠右的方案。中间列映射回自身，完整搜索一次就够了。

时间复杂度为 `O(n!) 上界`，辅助空间为 `O(n)`。

### 边界条件

n 为 1 时左半部分为空，答案完全来自中点分支。位掩码复杂度按题设的小整数范围计。

### Python 3

```python
class Solution:
    def totalNQueens(self, n: int) -> int:
        mask = (1 << n) - 1

        def count(columns, left, right):
            if columns == mask:
                return 1
            available = mask & ~(columns | left | right)
            total = 0
            while available:
                bit = available & -available
                available ^= bit
                total += count(columns | bit, (left | bit) << 1, (right | bit) >> 1)
            return total

        total = 0
        for col in range(n // 2):
            bit = 1 << col
            total += count(bit, bit << 1, bit >> 1)
        total *= 2
        if n & 1:
            mid = 1 << (n // 2)
            total += count(mid, mid << 1, mid >> 1)
        return total
```

## C++ 与 Java 的实现细节

只搜索首行左半边并将方案数翻倍，奇数阶单独处理中央列。后续用位掩码移除冲突列。搜索节点上界 O(n!)，递归空间 O(n)。

### C++

```cpp
class Solution {
    int solve(int full, int col, int l, int r) {
        if (col == full) return 1;
        int count = 0;
        for (int mask = full & ~(col | l | r); mask != 0; mask &= mask - 1) {
            int bit = mask & -mask;
            count += solve(full, col | bit, (l | bit) << 1, (r | bit) >> 1);
        }
        return count;
    }

public:
    int totalNQueens(int n) {
        int full = (1 << n) - 1, ans = 0;
        for (int i = 0; i < n / 2; i++) {
            int x = 1 << i;
            ans += 2 * solve(full, x, x << 1, x >> 1);
        }
        if (n % 2 == 1) {
            int x = 1 << (n / 2);
            ans += solve(full, x, x << 1, x >> 1);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    int solve(int full, int col, int l, int r) {
        if (col == full)
            return 1;
        int count = 0;
        for (int mask = full & ~(col | l | r); mask != 0; mask &= mask - 1) {
            int bit = mask & -mask;
            count += solve(full, col | bit, (l | bit) << 1, (r | bit) >> 1);
        }
        return count;
    }

    public int totalNQueens(int n) {
        int full = (1 << n) - 1, ans = 0;
        for (int i = 0; i < n / 2; i++) {
            int x = 1 << i;
            ans += 2 * solve(full, x, x << 1, x >> 1);
        }
        if (n % 2 == 1) {
            int x = 1 << (n / 2);
            ans += solve(full, x, x << 1, x >> 1);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 9 组、C++ 通过 2 + 7 组、Java 通过 2 + 7 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
