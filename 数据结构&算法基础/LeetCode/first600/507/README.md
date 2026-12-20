# 507. 完美数

简单 · 算法 · [原题](https://leetcode.cn/problems/perfect-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../506/README.md) · [下一题](../508/README.md)

判断一个正整数是否等于自身以外所有正因子的和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/perfect-number/submissions/764052946/) | 98/98 | 3 ms | 88.45% | 19.1 MB | 42.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 成对枚举真因子

预先加入一，从二枚举到整数平方根。每遇到一个因子就同时考虑它配对的商，累计值过大时立即返回。

### 为什么成立

每一对因子中至少有一个不超过平方根，因此所有真因子都会被枚举到。平方根与商相等时只加入一次。

时间复杂度为 `O(√n)`，辅助空间为 `O(1)`。

### 边界条件

一没有正真因子。正因子之和只增不减，提前判否不会漏掉解。

### Python 3

```python
from math import isqrt


class Solution:
    def checkPerfectNumber(self, num):
        if num < 2:
            return False
        total = 1
        for d in range(2, isqrt(num) + 1):
            if num % d == 0:
                total += d
                q = num // d
                if d != q:
                    total += q
                if total > num:
                    return False
        return total == num
```

## C++ 与 Java 的实现细节

从 2 枚举到平方根，发现因子时同时加上配对因子。平方根恰好为整数时只加一次，提前排除 1。时间 O(√n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool checkPerfectNumber(int num) {
        if (num <= 1) return false;
        long long sum = 1;
        for (int d = 2; d <= num / d; d++) {
            if (num % d != 0) continue;
            sum += d;
            if (d != num / d) sum += num / d;
            if (sum > num) return false;
        }
        return sum == num;
    }
};
```

### Java

```java
class Solution {
    public boolean checkPerfectNumber(int num) {
        if (num <= 1) return false;
        long sum = 1;
        for (int d = 2; d <= num / d; d++) {
            if (num % d != 0) continue;
            sum += d;
            if (d != num / d) sum += num / d;
            if (sum > num) return false;
        }
        return sum == num;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
