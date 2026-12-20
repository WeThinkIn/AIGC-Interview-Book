# 7. 整数反转

中等 · 算法 · [原题](https://leetcode.cn/problems/reverse-integer/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../6/README.md) · [下一题](../8/README.md)

反转十进制整数的有效数字，结果超出有符号 32 位整数范围时返回 0。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-integer/submissions/764033011/) | 1046/1046 | 0 ms | 100.00% | 19.1 MB | 39.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在负数范围中逐位反转

始终用非正数累积。对非正的 x 做 divmod(x, −10)，余数落在 −9 到 0，商取反后正好删掉末位。每次乘十之前，先检查已经反转的高位与下一位。

### 为什么成立

负数一侧能容纳最小整数。前缀低于 −214748364 时追加任意一位都会越界，等于该值时再按最终符号把末位限制为 7 或 8。d 是数字位数。

时间复杂度为 `O(d)`，辅助空间为 `O(1)`。

### 边界条件

直接对 −2147483648 取正绝对值会超出题设范围。120 反转时开始的零不会产生多余位数。

### Python 3

```python
class Solution:
    def reverse(self, x: int) -> int:
        positive = x >= 0
        if positive:
            x = -x
        value = 0
        last = 7 if positive else 8
        while x:
            q, digit = divmod(x, -10)
            if value < -214748364 or (value == -214748364 and digit < -last):
                return 0
            value = value * 10 + digit
            x = -q
        return -value if positive else value
```

## C++ 与 Java 的实现细节

使用带符号余数直接处理负数，每次乘十前按上下界的商和末位检查溢出。全程只用 32 位有符号整数。时间 O(位数)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int reverse(int x) {
        int result = 0;
        while (x != 0) {
            int digit = x % 10;
            x /= 10;
            if (result > INT_MAX / 10 || (result == INT_MAX / 10 && digit > 7) ||
                result < INT_MIN / 10 || (result == INT_MIN / 10 && digit < -8))
                return 0;
            result = result * 10 + digit;
        }
        return result;
    }
};
```

### Java

```java
class Solution {
    public int reverse(int x) {
        int result = 0;
        while (x != 0) {
            int digit = x % 10;
            x /= 10;
            if (result > Integer.MAX_VALUE / 10
                || (result == Integer.MAX_VALUE / 10 && digit > 7)
                || result < Integer.MIN_VALUE / 10
                || (result == Integer.MIN_VALUE / 10 && digit < -8))
                return 0;
            result = result * 10 + digit;
        }
        return result;
    }
}
```

## 本地复核

Python 3 通过 3 + 109 组、C++ 通过 3 + 13 组、Java 通过 3 + 13 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
