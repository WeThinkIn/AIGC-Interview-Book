# 29. 两数相除

中等 · 算法 · [原题](https://leetcode.cn/problems/divide-two-integers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../28/README.md) · [下一题](../30/README.md)

不使用乘法、除法和取余，得到向零截断的 32 位有符号商。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/divide-two-integers/submissions/764033685/) | 994/994 | 0 ms | 100.00% | 18.9 MB | 97.40% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在负数域中倍增，再逐位扣减

先把两个数都转成非正值。通过加法把除数和对应的商一起倍增，找到可以扣掉的最大块。再从高位向低位检查，能扣就把当前块记入商。

### 为什么成立

每轮开始时余数绝对值小于当前块的两倍，因此当前位最多使用一次。处理完最小块后，余数绝对值小于除数绝对值，恢复符号即为向零截断。

时间复杂度为 `O(1 + log(|商|+1))`，辅助空间为 `O(1)`。

### 边界条件

最小整数除以 −1 必须饱和到 2147483647。倍增之前先比较半个负边界，避免在判断表达式里就发生溢出。

### Python 3

```python
class Solution:
    def divide(self, dividend: int, divisor: int) -> int:
        if dividend == -2147483648 and divisor == -1:
            return 2147483647
        negative = (dividend < 0) != (divisor < 0)
        a = dividend if dividend < 0 else -dividend
        b = divisor if divisor < 0 else -divisor
        if a > b:
            return 0
        step, add = b, -1
        while step >= -1073741824 and step + step >= a:
            step += step
            add += add
        quotient = 0
        while True:
            if step >= a:
                a -= step
                quotient += add
            if add == -1:
                break
            step >>= 1
            add >>= 1
        return quotient if negative else -quotient
```

## C++ 与 Java 的实现细节

把两个操作数都转成非正数，先用加法倍增除数，再按倍数由大到小尝试扣除。负数范围能包含最小整数，唯一正溢出提前截断。时间 O(log(|商|+2))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int divide(int dividend, int divisor) {
        if (dividend == INT_MIN && divisor == -1) return INT_MAX;
        bool positive = (dividend < 0) == (divisor < 0);
        int left = dividend > 0 ? -dividend : dividend;
        int unit = divisor > 0 ? -divisor : divisor;
        int step = -1, ans = 0;
        while (unit >= -1073741824 && unit + unit >= left) {
            unit += unit;
            step += step;
        }
        while (true) {
            if (left <= unit) {
                left -= unit;
                ans += step;
            }
            if (step == -1) break;
            unit = -(-(unit + 1) >> 1) - 1;
            step = -(-(step + 1) >> 1) - 1;
        }
        return positive ? -ans : ans;
    }
};
```

### Java

```java
class Solution {
    public int divide(int dividend, int divisor) {
        if (dividend == Integer.MIN_VALUE && divisor == -1)
            return Integer.MAX_VALUE;
        boolean positive = (dividend < 0) == (divisor < 0);
        int left = dividend > 0 ? -dividend : dividend;
        int unit = divisor > 0 ? -divisor : divisor;
        int step = -1, ans = 0;
        while (unit >= -1073741824 && unit + unit >= left) {
            unit += unit;
            step += step;
        }
        while (true) {
            if (left <= unit) {
                left -= unit;
                ans += step;
            }
            if (step == -1)
                break;
            unit = unit >> 1;
            step = step >> 1;
        }
        return positive ? -ans : ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 148 组、C++ 通过 2 + 14 组、Java 通过 2 + 14 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
