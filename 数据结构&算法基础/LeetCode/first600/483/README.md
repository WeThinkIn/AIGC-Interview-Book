# 483. 最小好进制

困难 · 算法 · [原题](https://leetcode.cn/problems/smallest-good-base/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../482/README.md) · [下一题](../484/README.md)

给定十进制正整数字符串，找出使其各位均为一的最小进制。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/smallest-good-base/submissions/764051894/) | 109/109 | 2 ms | 97.73% | 19.1 MB | 55.68% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从最长全一表示开始二分进制

从二进制允许的最大位数开始，逐次减小最高指数。固定指数后，对进制二分查找，用整数等比和精确判断是否等于目标。

### 为什么成立

等比和随进制和项数分别严格增加。同一目标若能用更多位的一表示，对应进制一定更小。因而降序枚举位数第一次成功时进制最小。

时间复杂度为 `O(log² N · log log N)，按整数幂快速计算的运算次数计`，辅助空间为 `O(log N) 位`。

### 边界条件

用位长给出根的整数上界，避免浮点取根遗漏候选。若三位及以上都无解，N−1 进制下的 11 总是可行。

### Python 3

```python
class Solution:
    def smallestGoodBase(self, n):
        target = int(n)
        for power in range(target.bit_length() - 1, 1, -1):
            lo = 2
            hi = 1 << ((target.bit_length() + power - 1) // power)
            while lo <= hi:
                base = (lo + hi) // 2
                value = (base ** (power + 1) - 1) // (base - 1)
                if value == target:
                    return str(base)
                if value < target:
                    lo = base + 1
                else:
                    hi = base - 1
        return str(target - 1)
```

## C++ 与 Java 的实现细节

全一表示的位数越多，底数越小。从可能的最大位数向下枚举，固定长度时用单调性二分底数。用乘前除法判断是否超过目标，避免溢出与浮点误差。若只剩两位，底数一定是原数减一。时间上界 O(log³ N)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    string smallestGoodBase(string n) {
        long long x = stoll(n);
        for (int len = 60; len >= 3; len--) {
            long long l = 2, r = min(x - 1, 1LL << ((60 + len - 2) / (len - 1)));
            while (l <= r) {
                long long mid = l + (r - l) / 2, total = 1;
                for (int j = 1; j < len; j++) {
                    if (total > (x - 1) / mid) {
                        total = x + 1;
                        break;
                    }
                    total = total * mid + 1;
                }
                if (total == x) return to_string(mid);
                if (total < x)
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return to_string(x - 1);
    }
};
```

### Java

```java
class Solution {
    public String smallestGoodBase(String n) {
        long x = Long.parseLong(n);
        for (int len = 60; len >= 3; len--) {
            long l = 2, r = Math.min(x - 1, 1L << ((60 + len - 2) / (len - 1)));
            while (l <= r) {
                long mid = l + (r - l) / 2, total = 1;
                for (int j = 1; j < len; j++) {
                    if (total > (x - 1) / mid) {
                        total = x + 1;
                        break;
                    }
                    total = total * mid + 1;
                }
                if (total == x) return Long.toString(mid);
                if (total < x)
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return Long.toString(x - 1);
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
