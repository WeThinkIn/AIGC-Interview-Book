# 479. 最大回文数乘积

困难 · 算法 · [原题](https://leetcode.cn/problems/largest-palindrome-product/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../478/README.md) · [下一题](../480/README.md)

求两个 n 位正整数乘积中最大的回文数，再对 1337 取余。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/largest-palindrome-product/submissions/764051646/) | 8/8 | 6 ms | 88.37% | 19.1 MB | 30.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按回文前半段倒序枚举，用判别式检查因子

令 p=10ⁿ，将候选写为 (p−i)p+L，L 是前半段反转得到的低位部分。若两因子为 p−a 和 p−b，则 ab=L+qp 且 a+b=i+q。枚举可能的进位 q，通过二次方程判断两个根是否为合法整数。

### 为什么成立

每个因子都小于 p，所以两者都要大于回文前半段 p−i，得到 a,b<i，进位最多为 (i−1)² 整除 p。按前半段从大到小枚举时，第一个可分解的回文数最大。题设 n 为二到八时都能找到满两倍位数的解。

时间复杂度为 `O(t·n+t³/10ⁿ)，t 为检查的前半段数量，按定宽整数计`，辅助空间为 `O(n)`。

### 边界条件

一位数情况单独返回 9。判别式须为完全平方数，根还须具有正确奇偶性并满足因子位数。

### Python 3

```python
from math import isqrt


class Solution:
    def largestPalindrome(self, n):
        if n == 1:
            return 9
        p = 10**n
        for i in range(1, 9 * p // 10 + 1):
            high = p - i
            low = int(str(high)[::-1])
            for carry in range((i - 1) ** 2 // p + 1):
                s = i + carry
                prod = low + p * carry
                disc = s * s - 4 * prod
                if disc < 0:
                    continue
                root = isqrt(disc)
                if root * root != disc or (s - root) % 2:
                    continue
                a, b = (s - root) // 2, (s + root) // 2
                if 1 <= a <= b <= 9 * p // 10:
                    return (high * p + low) % 1337
```

## C++ 与 Java 的实现细节

记 B 为 10 的 n 次方。把两因子写成 B−a 和 B−b，按前半段从大到小构造回文数。若前半段为 B−g，乘积低位的进位为 c，则 a+b=g+c，ab=反转后的低半段+cB。枚举进位后用判别式确认整数根，并核对因子位数。因 a、b 都小于 B，进位严格小于任一偏移量，所以两偏移量都小于 g。每个前半段耗时 O(n+1+g²/B)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int largestPalindrome(int n) {
        if (n == 1) return 9;
        long long base = 1;
        for (int i = 0; i < n; i++)
            base *= 10;
        for (long long gap = 1; gap <= 9 * base / 10; gap++) {
            long long high = base - gap, low = 0;
            for (long long x = high; x > 0; x /= 10)
                low = low * 10 + x % 10;
            for (long long carry = 0; carry <= (gap - 1) * (gap - 1) / base; carry++) {
                long long sum = gap + carry, prod = low + carry * base, disc = sum * sum - 4 * prod;
                if (disc < 0) continue;
                long long d = (long long)sqrt((double)disc);
                if (d * d != disc || (sum - d) % 2 != 0) continue;
                long long a = (sum - d) / 2, b = (sum + d) / 2;
                if (a >= 1 && b <= 9 * base / 10) return (int)((high * base + low) % 1337);
            }
        }
        return -1;
    }
};
```

### Java

```java
class Solution {
    public int largestPalindrome(int n) {
        if (n == 1) return 9;
        long base = 1;
        for (int i = 0; i < n; i++)
            base *= 10;
        for (long gap = 1; gap <= 9 * base / 10; gap++) {
            long high = base - gap, low = 0;
            for (long x = high; x > 0; x /= 10)
                low = low * 10 + x % 10;
            for (long carry = 0; carry <= (gap - 1) * (gap - 1) / base; carry++) {
                long sum = gap + carry, prod = low + carry * base, disc = sum * sum - 4 * prod;
                if (disc < 0) continue;
                long d = (long) Math.sqrt((double) disc);
                if (d * d != disc || (sum - d) % 2 != 0) continue;
                long a = (sum - d) / 2, b = (sum + d) / 2;
                if (a >= 1 && b <= 9 * base / 10) return (int) ((high * base + low) % 1337);
            }
        }
        return -1;
    }
}
```

## 本地复核

Python 3 通过 2 + 8 组、C++ 通过 2 + 6 组、Java 通过 2 + 6 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
