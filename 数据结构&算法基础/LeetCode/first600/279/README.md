# 279. 完全平方数

中等 · 算法 · [原题](https://leetcode.cn/problems/perfect-squares/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../278/README.md) · [下一题](../280/README.md)

求和恰为正整数 n 所需的最少完全平方数个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764030502/) | 589/589 | 0 ms | 100.00% | 19.2 MB | 52.91% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用平方和定理把候选个数限制为四类

先判断 n 是否为完全平方。除尽因子 4 后，若余数对 8 取模等于 7，则由勒让德三平方定理必须用四项。其余情况枚举第一项，检查剩余数能否写成一个平方。

### 为什么成立

拉格朗日四平方定理给出四项上界。不能表示为三平方之和的正整数恰为 4ᵃ(8b+7)。两个平方的和若能被 4 整除，两项底数都为偶数，因此除尽因子 4 也不影响两平方判定。排除 1、2、4 后只剩 3。

时间复杂度为 `O(√n) 次整数平方检查`，辅助空间为 `O(1) 个整数`。

### 边界条件

使用 isqrt 做整数判断，避免浮点舍入。该循环要求 n 为正，若扩展到零必须先返回零。

### Python 3

```python
from math import isqrt


class Solution:
    def numSquares(self, n):
        def square(x):
            return isqrt(x) ** 2 == x

        if square(n):
            return 1
        # 勒让德三平方定理排除 4^a(8b+7)。
        while n % 4 == 0:
            n //= 4
        if n % 8 == 7:
            return 4
        for i in range(1, isqrt(n) + 1):
            if square(n - i * i):
                return 2
        return 3
```

## C++ 与 Java 的实现细节

先检查完全平方数。勒让德三平方定理给出恰需四项的形式 4ᵃ(8b+7)，其余只要再枚举是否能表示成两项。时间 O(√n)，空间 O(1)。

### C++

```cpp
class Solution {
    bool square(int n) {
        int x = sqrt(n);
        return x * x == n;
    }

public:
    int numSquares(int n) {
        if (square(n)) return 1;
        while (n % 4 == 0) n /= 4;
        if (n % 8 == 7) return 4;
        for (int i = 1; i * i < n; i++)
            if (square(n - i * i)) return 2;
        return 3;
    }
};
```

### Java

```java
class Solution {
    private boolean square(int n) {
        int x = (int) Math.sqrt(n);
        return x * x == n;
    }
    public int numSquares(int n) {
        if (square(n))
            return 1;
        while (n % 4 == 0) n /= 4;
        if (n % 8 == 7)
            return 4;
        for (int i = 1; i * i < n; i++)
            if (square(n - i * i))
                return 2;
        return 3;
    }
}
```

## 本地复核

Python 3 通过 2 + 202 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
