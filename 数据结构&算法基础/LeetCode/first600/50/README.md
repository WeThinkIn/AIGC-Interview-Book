# 50. Pow(x, n)

中等 · 算法 · [原题](https://leetcode.cn/problems/powx-n/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../49/README.md) · [下一题](../51/README.md)

计算浮点底数的整数次幂，指数可以为负数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/powx-n/submissions/764034676/) | 309/309 | 0 ms | 100.00% | 19.4 MB | 13.32% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二进制快速幂与大指数的舍入误差

普通指数按二进制位逐次平方，只把选中的幂乘入结果。指数绝对值达到 65536 时，改用 exp(n × log(|x|)) 求绝对值，再根据底数符号和指数奇偶性恢复符号。此阈值用于控制浮点误差。

### 为什么成立

指数每次右移一位，底数平方，使当前底数对应下一位的权值。对于非零底数，取绝对值后幂运算也等价于对数乘以指数再取指数函数。后者能避免接近 1 的底数先取倒数再反复平方时将早期舍入误差放大。

时间复杂度为 `O(log(1+|n|) + 1)，按双精度运算计`，辅助空间为 `O(1)`。

### 边界条件

先处理零次幂和零底数，避免对零取对数。底数接近 −1 且指数绝对值达十亿时，微小舍入误差也可能改变第五位小数。负底数的奇数次幂须保留负号。

### Python 3

```python
from math import exp, log


class Solution:
    def myPow(self, x: float, n: int) -> float:
        if n == 0:
            return 1.0
        if x == 0:
            return 0.0
        if abs(n) >= 65536:
            magnitude = exp(n * log(abs(x)))
            return -magnitude if x < 0 and n & 1 else magnitude

        if n < 0:
            x, n = 1.0 / x, -n
        value = 1.0
        while n:
            if n & 1:
                value *= x
            n >>= 1
            if n:
                x *= x
        return value
```

## C++ 与 Java 的实现细节

先把指数扩展为 64 位再取相反数，负指数转换成倒数的正幂。按位累乘选中的平方项，时间 O(log(|n|+1))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    double myPow(double x, int n) {
        long long e = n;
        if (e < 0) {
            x = 1 / x;
            e = -e;
        }
        double value = 1;
        while (e > 0) {
            if ((e & 1) != 0) value *= x;
            e >>= 1;
            if (e != 0) x *= x;
        }
        return value;
    }
};
```

### Java

```java
class Solution {
    public double myPow(double x, int n) {
        long e = n;
        if (e < 0) {
            x = 1 / x;
            e = -e;
        }
        double value = 1;
        while (e > 0) {
            if ((e & 1) != 0)
                value *= x;
            e >>= 1;
            if (e != 0)
                x *= x;
        }
        return value;
    }
}
```

## 本地复核

Python 3 通过 3 + 115 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
